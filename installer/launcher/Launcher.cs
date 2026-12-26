// stemlab başlatıcısı.
//
// Kurulum klasöründeki Python ile uygulamayı çalıştırır:
//   stemlab.exe      -> python\pythonw.exe -I -X utf8 -m stemlab.desktop   (pencereli, konsolsuz)
//   stemlab-cli.exe  -> python\python.exe  -I -X utf8 -m stemlab.cli       (komut satırı; CLI tanımıyla derlenir)
//
// .NET Framework 4 ile gelen csc.exe (C# 5) ile derlenir; yeni dil özellikleri kullanılmaz.
using System;
using System.Diagnostics;
using System.IO;
using System.Text;

internal static class Program
{
#if !CLI
    [System.Runtime.InteropServices.DllImport("user32.dll", CharSet = System.Runtime.InteropServices.CharSet.Unicode)]
    private static extern int MessageBoxW(IntPtr owner, string text, string caption, uint type);
#endif

    private static void Fail(string message)
    {
#if CLI
        Console.Error.WriteLine(message);
#else
        MessageBoxW(IntPtr.Zero, message, "stemlab", 0x10);
#endif
    }

    // Windows komut satırı kurallarına göre tek bir bağımsız değişkeni tırnaklar.
    private static string Quote(string arg)
    {
        if (arg.Length > 0 && arg.IndexOfAny(new[] { ' ', '\t', '\n', '\v', '"' }) < 0)
        {
            return arg;
        }
        var result = new StringBuilder("\"");
        int backslashes = 0;
        foreach (char c in arg)
        {
            if (c == '\\')
            {
                backslashes++;
            }
            else if (c == '"')
            {
                result.Append('\\', backslashes * 2 + 1);
                result.Append('"');
                backslashes = 0;
            }
            else
            {
                result.Append('\\', backslashes);
                result.Append(c);
                backslashes = 0;
            }
        }
        result.Append('\\', backslashes * 2);
        result.Append('"');
        return result.ToString();
    }

    private static int Main(string[] args)
    {
        string root = AppDomain.CurrentDomain.BaseDirectory;
#if CLI
        string python = Path.Combine(root, "python", "python.exe");
        string module = "stemlab.cli";
        bool wait = true;
#else
        string python = Path.Combine(root, "python", "pythonw.exe");
        string module = "stemlab.desktop";
        // Öz sınamada çıkış kodu gerekir; olağan kullanımda başlatıcı hemen kapanır.
        bool wait = Array.IndexOf(args, "--self-test") >= 0 || Array.IndexOf(args, "--wait") >= 0;
#endif
        if (!File.Exists(python))
        {
            Fail("stemlab kurulumu eksik: " + python + " bulunamadı. Lütfen programı yeniden kurun.");
            return 1;
        }

        // -X utf8: çıktı bir dosyaya ya da başka bir programa aktarılırken Türkçe harfler bozulmasın.
        var command = new StringBuilder("-I -X utf8 -m " + module);
        foreach (string arg in args)
        {
            if (arg == "--wait")
            {
                continue;
            }
            command.Append(' ');
            command.Append(Quote(arg));
        }

        var info = new ProcessStartInfo(python, command.ToString());
        info.UseShellExecute = false;
#if !CLI
        // Komut satırında göreli dosya yolları kullanıcının bulunduğu klasöre göre çözülmelidir;
        // çalışma klasörü yalnızca pencereli uygulamada kurulum klasörüne alınır.
        info.WorkingDirectory = root;
#endif
        try
        {
            using (Process process = Process.Start(info))
            {
                if (!wait)
                {
                    return 0;
                }
                process.WaitForExit();
                return process.ExitCode;
            }
        }
        catch (Exception error)
        {
            Fail("stemlab başlatılamadı: " + error.Message);
            return 1;
        }
    }
}
