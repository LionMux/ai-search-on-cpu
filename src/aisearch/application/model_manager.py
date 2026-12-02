"""Model preset catalog, HF discovery/download, compatibility checks, and provider factory."""

from __future__ import annotations

import contextlib
import json
import logging
from pathlib import Path
from typing import Any

from aisearch.adapters import config as adapters_config
from aisearch.adapters.embeddings import config as emb_config
from aisearch.adapters.embeddings import fastembed_onnx, llama_embedder, onnx_multimodal_gemma
from aisearch.adapters.llm import config as llm_config
from aisearch.adapters.models import hf_downloader
from aisearch.application import config, lifecycle
from aisearch.domain import models
from aisearch.ports import interfaces

_LOGGER = logging.getLogger(__name__)


class ModelManagerService:
    """Manages local LLM and embedding presets, custom HF GGUFs, and compatibility checks."""

    def __init__(
        self,
        adapters_cfg: adapters_config.AdaptersConfig,
        hardware_probe: interfaces.HardwareProbe,
        downloader: interfaces.ModelDownloader,
        lifecycle_mgr: lifecycle.DefaultModelLifecycleManager,
        mgr_cfg: config.ModelManagerConfig = config.DEFAULT_APPLICATION_CONFIG.models,
    ) -> None:
        self._adapters_cfg = adapters_cfg
        self._probe = hardware_probe
        self._downloader = downloader
        self._lifecycle = lifecycle_mgr
        self._cfg = mgr_cfg
        self._registry_path = (
            self._adapters_cfg.paths.models_dir / self._cfg.custom_registry_filename
        )
        self._custom_llm_profiles: dict[str, models.ModelProfile] = {}
        self._custom_embedding_profiles: dict[str, models.EmbeddingProfile] = {}
        self._load_custom_registry()

    def list_llm_presets(self) -> list[models.ModelProfile]:
        """Return curated LLM presets plus any registered custom GGUF models."""
        merged = dict(self._adapters_cfg.llm_presets)
        merged.update(self._custom_llm_profiles)
        return list(merged.values())

    def list_embedding_presets(self) -> list[models.EmbeddingProfile]:
        """Return curated embedding presets plus any registered custom HF profiles."""
        merged = dict(self._adapters_cfg.embedding_presets)
        merged.update(self._custom_embedding_profiles)
        return list(merged.values())

    def get_llm_profile(self, model_id: str | None = None) -> models.ModelProfile:
        """Resolve an LLM ModelProfile by ID or return the default preset."""
        target_id = model_id or self._cfg.default_llm_model_id
        if target_id in self._custom_llm_profiles:
            return self._custom_llm_profiles[target_id]
        if target_id in self._adapters_cfg.llm_presets:
            return self._adapters_cfg.llm_presets[target_id]
        raise KeyError(f"LLM-профиль '{target_id}' не найден.")

    def get_embedding_profile(self, model_id: str | None = None) -> models.EmbeddingProfile:
        """Resolve an EmbeddingProfile by ID or return the default preset."""
        target_id = model_id or self._cfg.default_embedding_model_id
        if target_id in self._custom_embedding_profiles:
            return self._custom_embedding_profiles[target_id]
        if target_id in self._adapters_cfg.embedding_presets:
            return self._adapters_cfg.embedding_presets[target_id]
        raise KeyError(f"Embedding-профиль '{target_id}' не найден.")

    def check_model_compatibility(
        self,
        profile: models.ModelProfile,
        target_dir: Path | None = None,
    ) -> models.CompatibilityReport:
        """Evaluate EffectiveRAMBudget, AVX2 compatibility, and disk space before download/run."""
        resolved_dir = target_dir or (
            self._adapters_cfg.paths.embedding_models_dir
            if profile.role == models.ModelRole.EMBEDDING
            else self._adapters_cfg.paths.llm_models_dir
        )
        return self._probe.check_compatibility(
            required_ram_mb=profile.estimated_ram_mb,
            required_disk_mb=profile.estimated_disk_mb,
            requires_avx2=profile.requires_avx2,
            target_dir=resolved_dir,
        )

    def inspect_hf_repo(
        self,
        url_or_repo: str,
        hf_token: str | None = None,
    ) -> tuple[str, str | None, list[models.HFRepoFile]]:
        """Parse HF URL/repo ID and list available single and split GGUF quantizations."""
        repo_id, requested_file = self._downloader.parse_hf_url(url_or_repo)
        files = self._downloader.list_gguf_files(repo_id, hf_token=hf_token)
        return repo_id, requested_file, files

    def download_preset_or_hf_model(
        self,
        url_or_repo_or_preset: str,
        filename: str | None = None,
        role: models.ModelRole = models.ModelRole.LLM,
        on_progress: interfaces.DownloadProgressCb | None = None,
        cancel: models.CancelToken | None = None,
        hf_token: str | None = None,
        include_mmproj: bool = False,
    ) -> models.ModelProfile:
        """Download a preset or custom HF GGUF/ONNX model after RAM/AVX2/disk/quant checks."""
        active_cancel = cancel or models.CancelToken()
        preset_profile = self._find_preset_by_id(url_or_repo_or_preset, role)
        if preset_profile is not None and preset_profile.backend == self._cfg.fastembed_backend:
            return self._download_fastembed_preset(
                preset_profile=preset_profile,
                on_progress=on_progress,
                cancel=active_cancel,
            )
        if (
            preset_profile is not None
            and preset_profile.backend == self._cfg.onnx_multimodal_backend
        ):
            return self._download_onnx_multimodal_preset(
                preset_profile=preset_profile,
                on_progress=on_progress,
                cancel=active_cancel,
                hf_token=hf_token,
            )

        requested_file: str | None
        if preset_profile is not None:
            repo_id = preset_profile.repo_id
            requested_file = filename or preset_profile.filename
        else:
            repo_id, parsed_file = self._downloader.parse_hf_url(url_or_repo_or_preset)
            requested_file = filename or parsed_file

        repo_files = self._downloader.list_gguf_files(repo_id, hf_token=hf_token)
        if not repo_files:
            raise ValueError(f"В репозитории '{repo_id}' не найдено GGUF-файлов.")

        chosen = self._select_repo_file(repo_files, requested_file)
        candidate_profile = self._build_downloaded_profile(
            repo_id=repo_id,
            repo_file=chosen,
            role=role,
            preset=preset_profile,
        )

        if role == models.ModelRole.EMBEDDING:
            temp_emb = emb_config.build_custom_gguf_embedding_profile(candidate_profile)
            llama_embedder.validate_embedding_quantization(temp_emb)

        target_dir = (
            self._adapters_cfg.paths.embedding_models_dir
            if role == models.ModelRole.EMBEDDING
            else self._adapters_cfg.paths.llm_models_dir
        )

        self._lifecycle.enter_phase(models.Phase.DOWNLOAD)
        try:
            local_path = self._downloader.download_model(
                repo_id=repo_id,
                repo_file=chosen,
                target_dir=target_dir,
                on_progress=on_progress,
                cancel=active_cancel,
                hf_token=hf_token,
            )
        finally:
            self._lifecycle.release_phase(models.Phase.DOWNLOAD)

        final_profile = models.ModelProfile(
            model_id=candidate_profile.model_id,
            display_name=candidate_profile.display_name,
            role=candidate_profile.role,
            repo_id=candidate_profile.repo_id,
            filename=candidate_profile.filename,
            quantization=candidate_profile.quantization,
            estimated_ram_mb=candidate_profile.estimated_ram_mb,
            estimated_disk_mb=candidate_profile.estimated_disk_mb,
            context_length=candidate_profile.context_length,
            requires_avx2=candidate_profile.requires_avx2,
            suppress_thinking=candidate_profile.suppress_thinking,
            is_preset=candidate_profile.is_preset,
            local_path=local_path,
            shard_filenames=chosen.shard_filenames,
            sha256=chosen.sha256,
            backend="llama_server",
            description=candidate_profile.description,
            mmproj_filename=candidate_profile.mmproj_filename,
            mmproj_local_path=candidate_profile.mmproj_local_path,
        )

        if include_mmproj and final_profile.mmproj_filename:
            self._download_mmproj_for_profile(
                profile=final_profile,
                on_progress=on_progress,
                cancel=active_cancel,
                hf_token=hf_token,
            )

        if role == models.ModelRole.LLM:
            self._custom_llm_profiles[final_profile.model_id] = final_profile
        else:
            emb_prof = (
                self._adapters_cfg.embedding_presets[final_profile.model_id]
                if final_profile.model_id in self._adapters_cfg.embedding_presets
                else emb_config.build_custom_gguf_embedding_profile(final_profile)
            )
            self._custom_embedding_profiles[final_profile.model_id] = models.EmbeddingProfile(
                model_id=emb_prof.model_id,
                display_name=emb_prof.display_name,
                dimension=emb_prof.dimension,
                max_tokens=emb_prof.max_tokens,
                query_prefix=emb_prof.query_prefix,
                passage_prefix=emb_prof.passage_prefix,
                abstention_thresholds=emb_prof.abstention_thresholds,
                allowed_quantizations=emb_prof.allowed_quantizations,
                forbidden_quantizations=emb_prof.forbidden_quantizations,
                is_calibrated=emb_prof.is_calibrated,
                backend=emb_prof.backend,
                model_profile=final_profile,
            )

        self._save_custom_registry()
        return final_profile

    def download_mmproj(
        self,
        model_id: str,
        on_progress: interfaces.DownloadProgressCb | None = None,
        cancel: models.CancelToken | None = None,
        hf_token: str | None = None,
    ) -> Path:
        """Download the multimodal projector (mmproj) GGUF for a preset/custom LLM."""
        profile = self.get_llm_profile(model_id)
        if not profile.mmproj_filename:
            raise ValueError(self._cfg.mmproj_missing_msg.format(model_id=model_id))
        active_cancel = cancel or models.CancelToken()
        return self._download_mmproj_for_profile(
            profile=profile,
            on_progress=on_progress,
            cancel=active_cancel,
            hf_token=hf_token,
        )

    def _download_mmproj_for_profile(
        self,
        profile: models.ModelProfile,
        on_progress: interfaces.DownloadProgressCb | None,
        cancel: models.CancelToken,
        hf_token: str | None,
    ) -> Path:
        if not profile.mmproj_filename:
            raise ValueError(self._cfg.mmproj_missing_msg.format(model_id=profile.model_id))
        dest_path = profile.mmproj_local_path or (
            self._adapters_cfg.paths.llm_models_dir / Path(profile.mmproj_filename).name
        )
        if dest_path.is_file():
            return dest_path

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dl_files_fn = getattr(self._downloader, "download_files", None)
        self._lifecycle.enter_phase(models.Phase.DOWNLOAD)
        try:
            if callable(dl_files_fn):
                downloaded_list = dl_files_fn(
                    repo_id=profile.repo_id,
                    filenames=(profile.mmproj_filename,),
                    target_dir=dest_path.parent,
                    on_progress=on_progress,
                    cancel=cancel,
                    hf_token=hf_token,
                    preserve_subdirs=False,
                )
                downloaded = Path(downloaded_list[0])
            else:
                repo_files = self._downloader.list_gguf_files(profile.repo_id, hf_token=hf_token)
                chosen = self._select_repo_file(repo_files, profile.mmproj_filename)
                downloaded = self._downloader.download_model(
                    repo_id=profile.repo_id,
                    repo_file=chosen,
                    target_dir=dest_path.parent,
                    on_progress=on_progress,
                    cancel=cancel,
                    hf_token=hf_token,
                )
        finally:
            self._lifecycle.release_phase(models.Phase.DOWNLOAD)

        if downloaded != dest_path and downloaded.is_file():
            downloaded.replace(dest_path)
        return dest_path

    def register_custom_gguf(
        self,
        local_path: Path,
        role: models.ModelRole,
        model_id: str | None = None,
        dimension: int | None = None,
    ) -> models.ModelProfile:
        """Register an existing local GGUF file as an LLM or uncalibrated EmbeddingProfile."""
        quant = hf_downloader.extract_quantization_tag(local_path.name)
        size_mb = (
            max(1, int(local_path.stat().st_size // (1024 * 1024)))
            if local_path.is_file()
            else 0
        )
        resolved_id = model_id or local_path.stem.lower()
        profile = models.ModelProfile(
            model_id=resolved_id,
            display_name=local_path.stem,
            role=role,
            repo_id="local",
            filename=local_path.name,
            quantization=quant,
            estimated_ram_mb=int(size_mb * 1.25) + 400,
            estimated_disk_mb=size_mb,
            context_length=4096,
            requires_avx2=True,
            suppress_thinking=role == models.ModelRole.LLM,
            is_preset=False,
            local_path=local_path,
            backend="llama_server",
        )
        if role == models.ModelRole.EMBEDDING:
            emb_prof = emb_config.build_custom_gguf_embedding_profile(profile, dimension=dimension)
            llama_embedder.validate_embedding_quantization(emb_prof)
            self._custom_embedding_profiles[resolved_id] = emb_prof
        else:
            self._custom_llm_profiles[resolved_id] = profile
        self._save_custom_registry()
        return profile

    @staticmethod
    def build_llama_server_config(
        llama_cfg: adapters_config.LlamaServerConfig,
    ) -> llm_config.LlamaServerConfig:
        """Build llm_config.LlamaServerConfig from adapters_cfg.llama_server."""
        return llm_config.LlamaServerConfig(
            explicit_binary_path=llama_cfg.explicit_binary_path,
            startup_poll_interval_s=llama_cfg.health_poll_interval_s,
            http_request_timeout_s=llama_cfg.request_timeout_s,
            stop_timeout_s=llama_cfg.shutdown_timeout_s,
            log_ring_buffer_lines=llama_cfg.stdout_ring_buffer_lines,
            default_n_ctx=llama_cfg.default_n_ctx,
            default_kv_cache_type=llama_cfg.cache_type_k,
            default_flash_attn=llama_cfg.default_flash_attn,
            default_batch_size=llama_cfg.default_batch_size,
            default_ubatch_size=llama_cfg.default_ubatch_size,
            embedding_ubatch_size=llama_cfg.embedding_ubatch_size,
            embedding_parallel_slots=llama_cfg.embedding_parallel_slots,
            default_reasoning_budget=llama_cfg.default_reasoning_budget,
            default_reasoning_budget_message=llama_cfg.default_reasoning_budget_message,
        )

    def create_embedding_provider(
        self,
        embedding_profile: models.EmbeddingProfile,
        runtime_cfg: models.LLMRuntimeConfig | None = None,
    ) -> interfaces.EmbeddingProvider:
        """Instantiate the appropriate EmbeddingProvider adapter for the given profile."""
        server_cfg = self.build_llama_server_config(self._adapters_cfg.llama_server)
        if embedding_profile.backend == self._cfg.onnx_multimodal_backend:
            model_dir = (
                embedding_profile.model_profile.local_path
                if (
                    embedding_profile.model_profile is not None
                    and embedding_profile.model_profile.local_path is not None
                )
                else self._adapters_cfg.paths.embedding_models_dir / embedding_profile.model_id
            )
            if not self._has_onnx_gemma_files(model_dir):
                fallback = self._resolve_downloaded_fallback_embedder(embedding_profile.model_id)
                if fallback is not None:
                    _LOGGER.warning(
                        self._cfg.onnx_fallback_log_template,
                        embedding_profile.model_id,
                        model_dir,
                        fallback.model_id,
                    )
                    fb_runtime = runtime_cfg or self.build_embedding_runtime_config(fallback)
                    return llama_embedder.LlamaServerEmbeddingProvider(
                        embedding_profile=fallback,
                        runtime_cfg=fb_runtime,
                        server_cfg=server_cfg,
                    )
            hw = self._probe.probe()
            return onnx_multimodal_gemma.OnnxMultimodalGemmaEmbedder(
                embedding_profile=embedding_profile,
                model_dir=model_dir,
                threads=max(1, hw.physical_cores),
            )

        if embedding_profile.backend == self._cfg.fastembed_backend:
            cache_dir = (
                str(embedding_profile.model_profile.local_path)
                if (
                    embedding_profile.model_profile is not None
                    and embedding_profile.model_profile.local_path is not None
                )
                else str(self._adapters_cfg.paths.embedding_models_dir / embedding_profile.model_id)
            )
            hw = self._probe.probe()
            return fastembed_onnx.FastEmbedOnnxProvider(
                embedding_profile=embedding_profile,
                cache_dir=cache_dir,
                threads=max(1, hw.physical_cores),
            )
        resolved_runtime = runtime_cfg or self.build_embedding_runtime_config(embedding_profile)
        return llama_embedder.LlamaServerEmbeddingProvider(
            embedding_profile=embedding_profile,
            runtime_cfg=resolved_runtime,
            server_cfg=server_cfg,
        )

    @staticmethod
    def _has_onnx_gemma_files(model_dir: Path) -> bool:
        gemma_cfg = emb_config.DEFAULT_ONNX_GEMMA_CONFIG
        text_nested = model_dir / gemma_cfg.text_model_relpath
        text_flat = model_dir / Path(gemma_cfg.text_model_relpath).name
        tok_file = model_dir / gemma_cfg.tokenizer_relpath
        return (text_nested.is_file() or text_flat.is_file()) and tok_file.is_file()

    def _resolve_downloaded_fallback_embedder(
        self,
        exclude_model_id: str,
    ) -> models.EmbeddingProfile | None:
        default_id = self._cfg.default_embedding_model_id
        if default_id == exclude_model_id:
            return None
        fallback = self._adapters_cfg.embedding_presets.get(default_id)
        if (
            fallback is not None
            and fallback.backend == "llama_server"
            and fallback.model_profile is not None
            and fallback.model_profile.local_path is not None
            and fallback.model_profile.local_path.is_file()
        ):
            return fallback
        return None

    def build_embedding_runtime_config(
        self,
        embedding_profile: models.EmbeddingProfile,
    ) -> models.LLMRuntimeConfig:
        """Build LLMRuntimeConfig for llama-server.exe --embedding using host P-cores & bin_dir."""
        hw = self._probe.probe()
        llama_cfg = self._adapters_cfg.llama_server
        resolved_bin = adapters_config.resolve_llama_server_binary(
            paths=self._adapters_cfg.paths,
            explicit_path=llama_cfg.explicit_binary_path,
        )
        return models.LLMRuntimeConfig(
            executable_path=resolved_bin,
            host=llama_cfg.host,
            port=0,
            n_ctx=min(embedding_profile.max_tokens, 4096),
            threads=max(1, hw.physical_cores),
            cache_type_k=llama_cfg.cache_type_k,
            cache_type_v=llama_cfg.cache_type_v,
            cache_prompt=False,
            suppress_thinking=False,
            chat_template_kwargs=(),
            startup_timeout_s=llama_cfg.startup_timeout_s,
            is_embedding_server=True,
        )

    def build_llm_runtime_config(
        self,
        profile: models.ModelProfile,
        n_ctx: int | None = None,
        reasoning_budget: int | None = None,
    ) -> models.LLMRuntimeConfig:
        """Build LLMRuntimeConfig using physical P-core count and KV-cache defaults."""
        hw = self._probe.probe()
        llama_cfg = self._adapters_cfg.llama_server
        resolved_bin = adapters_config.resolve_llama_server_binary(
            paths=self._adapters_cfg.paths,
            explicit_path=llama_cfg.explicit_binary_path,
        )
        default_ctx = profile.context_length or llama_cfg.default_n_ctx
        if n_ctx is None and hw.total_ram_mb < self._adapters_cfg.hardware.os_reserve_mb + 16000:
            default_ctx = min(default_ctx, llama_cfg.default_n_ctx)
        effective_n_ctx = n_ctx if n_ctx is not None else default_ctx
        effective_budget = (
            reasoning_budget
            if reasoning_budget is not None
            else llama_cfg.default_reasoning_budget
        )
        mmproj_path = (
            profile.mmproj_local_path
            if profile.mmproj_local_path is not None and profile.mmproj_local_path.is_file()
            else None
        )
        return models.LLMRuntimeConfig(
            executable_path=resolved_bin,
            host=llama_cfg.host,
            port=0,
            n_ctx=effective_n_ctx,
            threads=max(1, hw.physical_cores),
            cache_type_k=llama_cfg.cache_type_k,
            cache_type_v=llama_cfg.cache_type_v,
            cache_prompt=llama_cfg.cache_prompt,
            suppress_thinking=profile.suppress_thinking,
            chat_template_kwargs=llama_cfg.suppress_thinking_kwargs,
            startup_timeout_s=llama_cfg.startup_timeout_s,
            is_embedding_server=False,
            reasoning_budget=effective_budget,
            reasoning_budget_message=llama_cfg.default_reasoning_budget_message,
            mmproj_path=mmproj_path,
            image_max_tokens=llama_cfg.default_image_max_tokens,
        )

    def build_rebuild_warning(
        self,
        previous_model_id: str | None,
        new_model_id: str,
        has_indexed_sources: bool,
    ) -> str | None:
        """Return a user-facing warning when switching embedder will rebuild Layer-2 vectors."""
        if not has_indexed_sources or previous_model_id == new_model_id:
            return None
        return self._cfg.rebuild_warning_template.format(model_id=new_model_id)

    def _find_preset_by_id(
        self,
        model_id: str,
        role: models.ModelRole,
    ) -> models.ModelProfile | None:
        if role == models.ModelRole.LLM:
            return self._adapters_cfg.llm_presets.get(model_id)
        emb = self._adapters_cfg.embedding_presets.get(model_id)
        return emb.model_profile if emb is not None else None

    @staticmethod
    def _select_repo_file(
        repo_files: list[models.HFRepoFile],
        requested_file: str | None,
    ) -> models.HFRepoFile:
        if requested_file:
            req_lower = requested_file.lower()
            for item in repo_files:
                if (
                    item.filename.lower() == req_lower
                    or Path(item.filename).name.lower() == Path(req_lower).name
                    or item.quantization.lower() == req_lower
                ):
                    return item
            raise FileNotFoundError(
                f"Файл или квантизация '{requested_file}' не найдены в репозитории."
            )
        for preferred_quant in ("Q4_K_M", "Q8_0", "Q5_K_M"):
            for item in repo_files:
                if item.quantization == preferred_quant:
                    return item
        return repo_files[0]

    @staticmethod
    def _build_downloaded_profile(
        repo_id: str,
        repo_file: models.HFRepoFile,
        role: models.ModelRole,
        preset: models.ModelProfile | None,
    ) -> models.ModelProfile:
        if preset is not None and Path(preset.filename).name == Path(repo_file.filename).name:
            return preset
        disk_mb = (
            max(1, int(repo_file.size_bytes // (1024 * 1024)))
            if repo_file.size_bytes > 0
            else 500
        )
        ram_mb = int(disk_mb * 1.25) + 450
        slug = Path(repo_file.filename).name.replace(".gguf", "").lower()
        return models.ModelProfile(
            model_id=slug,
            display_name=f"{repo_id} ({repo_file.quantization})",
            role=role,
            repo_id=repo_id,
            filename=repo_file.filename,
            quantization=repo_file.quantization,
            estimated_ram_mb=ram_mb,
            estimated_disk_mb=disk_mb,
            context_length=preset.context_length if preset else 4096,
            requires_avx2=True,
            suppress_thinking=role == models.ModelRole.LLM,
            is_preset=False,
            shard_filenames=repo_file.shard_filenames,
            sha256=repo_file.sha256,
            backend="llama_server",
        )

    def _download_fastembed_preset(
        self,
        preset_profile: models.ModelProfile,
        on_progress: interfaces.DownloadProgressCb | None,
        cancel: models.CancelToken,
    ) -> models.ModelProfile:
        cancel.raise_if_cancelled()
        emb_prof = self.get_embedding_profile(preset_profile.model_id)
        cache_dir = (
            preset_profile.local_path
            or self._adapters_cfg.paths.embedding_models_dir / preset_profile.model_id
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._lifecycle.enter_phase(models.Phase.DOWNLOAD)
        try:
            provider = fastembed_onnx.FastEmbedOnnxProvider(
                embedding_profile=emb_prof,
                cache_dir=str(cache_dir),
            )
            provider.start()
            provider.stop()
        finally:
            self._lifecycle.release_phase(models.Phase.DOWNLOAD)

        if on_progress is not None:
            size_bytes = preset_profile.estimated_disk_mb * 1024 * 1024
            on_progress(
                models.DownloadProgress(
                    repo_id=preset_profile.repo_id,
                    filename=preset_profile.filename,
                    downloaded_bytes=size_bytes,
                    total_bytes=size_bytes,
                    percent=100.0,
                    speed_mbps=0.0,
                )
            )
        return preset_profile

    def _download_onnx_multimodal_preset(
        self,
        preset_profile: models.ModelProfile,
        on_progress: interfaces.DownloadProgressCb | None,
        cancel: models.CancelToken,
        hf_token: str | None,
    ) -> models.ModelProfile:
        cancel.raise_if_cancelled()
        target_dir = (
            preset_profile.local_path
            or self._adapters_cfg.paths.embedding_models_dir / preset_profile.model_id
        )
        filenames = (
            preset_profile.shard_filenames
            or emb_config.DEFAULT_ONNX_GEMMA_CONFIG.required_download_files
        )
        dl_files_fn = getattr(self._downloader, "download_files", None)
        if not callable(dl_files_fn):
            raise NotImplementedError(
                "Загрузчик не поддерживает многофайловую загрузку ONNX-моделей."
            )
        target_dir.mkdir(parents=True, exist_ok=True)
        self._lifecycle.enter_phase(models.Phase.DOWNLOAD)
        try:
            dl_files_fn(
                repo_id=preset_profile.repo_id,
                filenames=filenames,
                target_dir=target_dir,
                on_progress=on_progress,
                cancel=cancel,
                hf_token=hf_token,
                preserve_subdirs=True,
            )
        finally:
            self._lifecycle.release_phase(models.Phase.DOWNLOAD)
        return preset_profile

    def _load_custom_registry(self) -> None:
        if not self._registry_path.is_file():
            return
        try:
            raw = json.loads(self._registry_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(raw, dict):
            return

        for item in raw.get("llm", ()):
            with contextlib.suppress(Exception):
                prof = self._deserialize_model_profile(item)
                self._custom_llm_profiles[prof.model_id] = prof

        for item in raw.get("embedding", ()):
            with contextlib.suppress(Exception):
                emb = self._deserialize_embedding_profile(item)
                self._custom_embedding_profiles[emb.model_id] = emb

    def _save_custom_registry(self) -> None:
        payload = {
            "llm": [
                self._serialize_model_profile(prof)
                for prof in self._custom_llm_profiles.values()
            ],
            "embedding": [
                self._serialize_embedding_profile(emb)
                for emb in self._custom_embedding_profiles.values()
            ],
        }
        with contextlib.suppress(OSError):
            self._registry_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self._registry_path.with_suffix(".json.tmp")
            tmp_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp_path.replace(self._registry_path)

    @staticmethod
    def _serialize_model_profile(profile: models.ModelProfile) -> dict[str, Any]:
        return {
            "model_id": profile.model_id,
            "display_name": profile.display_name,
            "role": profile.role.value,
            "repo_id": profile.repo_id,
            "filename": profile.filename,
            "quantization": profile.quantization,
            "estimated_ram_mb": profile.estimated_ram_mb,
            "estimated_disk_mb": profile.estimated_disk_mb,
            "context_length": profile.context_length,
            "requires_avx2": profile.requires_avx2,
            "suppress_thinking": profile.suppress_thinking,
            "is_preset": profile.is_preset,
            "local_path": str(profile.local_path) if profile.local_path is not None else None,
            "shard_filenames": list(profile.shard_filenames),
            "sha256": profile.sha256,
            "backend": profile.backend,
            "description": profile.description,
            "mmproj_filename": profile.mmproj_filename,
            "mmproj_local_path": (
                str(profile.mmproj_local_path)
                if profile.mmproj_local_path is not None
                else None
            ),
        }

    @staticmethod
    def _deserialize_model_profile(data: dict[str, Any]) -> models.ModelProfile:
        local_raw = data.get("local_path")
        mmproj_raw = data.get("mmproj_local_path")
        return models.ModelProfile(
            model_id=str(data["model_id"]),
            display_name=str(data["display_name"]),
            role=models.ModelRole(str(data["role"])),
            repo_id=str(data["repo_id"]),
            filename=str(data["filename"]),
            quantization=str(data["quantization"]),
            estimated_ram_mb=int(data["estimated_ram_mb"]),
            estimated_disk_mb=int(data["estimated_disk_mb"]),
            context_length=int(data.get("context_length", 4096)),
            requires_avx2=bool(data.get("requires_avx2", True)),
            suppress_thinking=bool(data.get("suppress_thinking", True)),
            is_preset=bool(data.get("is_preset", False)),
            local_path=Path(str(local_raw)) if local_raw else None,
            shard_filenames=tuple(str(s) for s in data.get("shard_filenames", ())),
            sha256=data.get("sha256"),
            backend=str(data.get("backend", "llama_server")),
            description=str(data.get("description", "")),
            mmproj_filename=data.get("mmproj_filename"),
            mmproj_local_path=Path(str(mmproj_raw)) if mmproj_raw else None,
        )

    @classmethod
    def _serialize_embedding_profile(cls, emb: models.EmbeddingProfile) -> dict[str, Any]:
        thr = emb.abstention_thresholds
        return {
            "model_id": emb.model_id,
            "display_name": emb.display_name,
            "dimension": emb.dimension,
            "max_tokens": emb.max_tokens,
            "query_prefix": emb.query_prefix,
            "passage_prefix": emb.passage_prefix,
            "abstention_thresholds": {
                "hard_reject_threshold": thr.hard_reject_threshold,
                "answer_floor_threshold": thr.answer_floor_threshold,
                "is_calibrated": thr.is_calibrated,
                "calibration_note": thr.calibration_note,
            },
            "allowed_quantizations": list(emb.allowed_quantizations),
            "forbidden_quantizations": list(emb.forbidden_quantizations),
            "is_calibrated": emb.is_calibrated,
            "backend": emb.backend,
            "model_profile": (
                cls._serialize_model_profile(emb.model_profile)
                if emb.model_profile is not None
                else None
            ),
        }

    @classmethod
    def _deserialize_embedding_profile(cls, data: dict[str, Any]) -> models.EmbeddingProfile:
        thr_raw = data["abstention_thresholds"]
        mp_raw = data.get("model_profile")
        return models.EmbeddingProfile(
            model_id=str(data["model_id"]),
            display_name=str(data["display_name"]),
            dimension=int(data["dimension"]),
            max_tokens=int(data["max_tokens"]),
            query_prefix=str(data.get("query_prefix", "")),
            passage_prefix=str(data.get("passage_prefix", "")),
            abstention_thresholds=models.AbstentionConfig(
                hard_reject_threshold=float(thr_raw["hard_reject_threshold"]),
                answer_floor_threshold=float(thr_raw["answer_floor_threshold"]),
                is_calibrated=bool(thr_raw.get("is_calibrated", False)),
                calibration_note=str(thr_raw.get("calibration_note", "")),
            ),
            allowed_quantizations=tuple(str(q) for q in data.get("allowed_quantizations", ())),
            forbidden_quantizations=tuple(str(q) for q in data.get("forbidden_quantizations", ())),
            is_calibrated=bool(data.get("is_calibrated", False)),
            backend=str(data.get("backend", "llama_server")),
            model_profile=cls._deserialize_model_profile(mp_raw) if mp_raw else None,
        )
