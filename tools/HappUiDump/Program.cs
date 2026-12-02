using System.Diagnostics;
using System.Windows.Automation;

const string ProcessName = "Happ";
const int MaxDepth = 25;

var pids = Process.GetProcessesByName(ProcessName).Select(p => p.Id).ToHashSet();
if (pids.Count == 0) { Console.Error.WriteLine($"Процесс {ProcessName} не найден"); return 1; }

var windows = AutomationElement.RootElement.FindAll(TreeScope.Children, Condition.TrueCondition)
    .Cast<AutomationElement>()
    .Where(w => pids.Contains(w.Current.ProcessId))
    .ToList();
if (windows.Count == 0) { Console.Error.WriteLine("Окон нет (приложение в трее?)"); return 2; }

// Режим мыши: HappUiDump mouse <x> <y> — реальный клик по экранным координатам
if (args.Length == 3 && args[0] == "mouse")
{
    int mx = int.Parse(args[1]), my = int.Parse(args[2]);
    Console.WriteLine($"SetCursorPos={NativeMouse.SetCursorPos(mx, my)}");
    Thread.Sleep(200);
    NativeMouse.mouse_event(0x0002, 0, 0, 0, UIntPtr.Zero); // LEFTDOWN
    NativeMouse.mouse_event(0x0004, 0, 0, 0, UIntPtr.Zero); // LEFTUP
    return 0;
}
// Режим клика: HappUiDump click <x> <y> — Invoke кнопки, внутри чьего прямоугольника лежит точка
if (args.Length == 3 && args[0] == "click")
{
    var pt = new System.Windows.Point(double.Parse(args[1]), double.Parse(args[2]));
    var target = windows.SelectMany(w => w.FindAll(TreeScope.Descendants,
            new PropertyCondition(AutomationElement.ControlTypeProperty, ControlType.Button)).Cast<AutomationElement>())
        .FirstOrDefault(b => b.Current.BoundingRectangle.Contains(pt));
    if (target == null) { Console.Error.WriteLine("Кнопка не найдена"); return 3; }
    ((InvokePattern)target.GetCurrentPattern(InvokePattern.Pattern)).Invoke();
    Console.WriteLine($"Invoke: {target.Current.AutomationId} {target.Current.BoundingRectangle}");
    Thread.Sleep(2000);
    windows = AutomationElement.RootElement.FindAll(TreeScope.Children, Condition.TrueCondition)
        .Cast<AutomationElement>().Where(w => pids.Contains(w.Current.ProcessId)).ToList();
}
foreach (var w in windows) Dump(w, 0);
return 0;

static string Legacy(AutomationElement el) => "";

static void Dump(AutomationElement el, int depth)
{
    if (depth > MaxDepth) return;
    var c = el.Current;
    var value = el.TryGetCurrentPattern(ValuePattern.Pattern, out var vp) ? ((ValuePattern)vp).Current.Value : "";
    Console.WriteLine($"{new string(' ', depth * 2)}[{c.ControlType.ProgrammaticName.Replace("ControlType.", "")}] " +
        $"name='{c.Name}' id='{c.AutomationId.Split('.').Last()}' class='{c.ClassName}' value='{value}' " +
        $"rect={c.BoundingRectangle} enabled={c.IsEnabled} offscreen={c.IsOffscreen} help='{c.HelpText}' status='{c.ItemStatus}' legacy='{Legacy(el)}'");
    var walker = TreeWalker.RawViewWalker;
    for (var ch = walker.GetFirstChild(el); ch != null; ch = walker.GetNextSibling(ch))
        Dump(ch, depth + 1);
}

static class NativeMouse
{
    [System.Runtime.InteropServices.DllImport("user32.dll")] public static extern bool SetCursorPos(int x, int y);
    [System.Runtime.InteropServices.DllImport("user32.dll")] public static extern void mouse_event(uint f, uint dx, uint dy, uint d, UIntPtr e);
}

