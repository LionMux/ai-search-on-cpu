using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices.WindowsRuntime;
using System.Drawing;
using System.Drawing.Imaging;
using System.Runtime.InteropServices;
using System.Windows.Automation;
using Windows.Graphics.Imaging;
using Windows.Media.Ocr;
using Windows.Storage.Streams;

// Снимает окно Happ через PrintWindow (без доступа к экрану) и распознаёт текст Windows OCR.
var pids = Process.GetProcessesByName("Happ").Select(p => p.Id).ToHashSet();
var win = AutomationElement.RootElement.FindAll(TreeScope.Children, Condition.TrueCondition)
    .Cast<AutomationElement>().FirstOrDefault(w => pids.Contains(w.Current.ProcessId) && w.Current.Name.StartsWith("Happ"));
if (win == null) { Console.Error.WriteLine("Окно Happ не найдено"); return 1; }

var hwnd = new IntPtr(win.Current.NativeWindowHandle);
GetWindowRect(hwnd, out var r);
int w = r.Right - r.Left, h = r.Bottom - r.Top;
using var bmp = new Bitmap(w, h, PixelFormat.Format32bppArgb);
using (var g = Graphics.FromImage(bmp))
{
    var hdc = g.GetHdc();
    PrintWindow(hwnd, hdc, 2); // PW_RENDERFULLCONTENT
    g.ReleaseHdc(hdc);
}
var png = Path.Combine(AppContext.BaseDirectory, "happ.png");
bmp.Save(png, ImageFormat.Png);
Console.WriteLine($"Снимок: {png} ({w}x{h}) origin={r.Left};{r.Top}");

using var ms = new MemoryStream();
bmp.Save(ms, ImageFormat.Bmp);
using var ras = new InMemoryRandomAccessStream();
await ras.WriteAsync(ms.ToArray().AsBuffer());
ras.Seek(0);
var dec = await BitmapDecoder.CreateAsync(ras);
var sb = await dec.GetSoftwareBitmapAsync();
var engine = OcrEngine.TryCreateFromUserProfileLanguages();
if (engine == null) { Console.Error.WriteLine("OCR-движок недоступен"); return 2; }
var res = await engine.RecognizeAsync(sb);
foreach (var line in res.Lines)
{
    var b = line.Words[0].BoundingRect;
    Console.WriteLine($"y={(int)b.Y + r.Top} x={(int)b.X + r.Left}  {line.Text}");
}
return 0;

[DllImport("user32.dll")] static extern bool PrintWindow(IntPtr hwnd, IntPtr hdc, uint flags);
[DllImport("user32.dll")] static extern bool GetWindowRect(IntPtr hwnd, out RECT rect);
[StructLayout(LayoutKind.Sequential)] struct RECT { public int Left, Top, Right, Bottom; }
