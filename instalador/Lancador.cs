// Lancador do instalador universal (modo pronto, Python embutido).
// Roda a entrada Python com o interpretador que vem junto do programa (pasta python\),
// do mesmo jeito que o .bat fazia. C# 5 (compilador do .NET Framework 4).
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text;

internal static class Lancador
{
    static string Aspas(string s)
    {
        if (s.Length > 0 && s.IndexOfAny(new char[] { ' ', '\t', '"' }) < 0) return s;
        StringBuilder b = new StringBuilder("\"");
        int barras = 0;
        foreach (char c in s)
        {
            if (c == '\\') { barras++; continue; }
            if (c == '"') { b.Append('\\', barras * 2 + 1); b.Append('"'); barras = 0; continue; }
            b.Append('\\', barras); barras = 0; b.Append(c);
        }
        b.Append('\\', barras * 2); b.Append('"');
        return b.ToString();
    }

    [STAThread]
    public static int Main(string[] args)
    {
        string raiz = AppDomain.CurrentDomain.BaseDirectory;
        Dictionary<string, string> cfg = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        string arqCfg = Path.Combine(raiz, "lancador.cfg");
        if (!File.Exists(arqCfg)) return 20;
        foreach (string linha in File.ReadAllLines(arqCfg, Encoding.UTF8))
        {
            int i = linha.IndexOf('=');
            if (i > 0) cfg[linha.Substring(0, i).Trim()] = linha.Substring(i + 1).Trim();
        }
        string entrada = Path.Combine(raiz, cfg["entrada"].Replace('/', '\\'));
        if (!File.Exists(entrada)) return 21;
        bool janela = !cfg.ContainsKey("janela") || cfg["janela"] != "0";
        string py = Path.Combine(raiz, "python\\" + (janela ? "pythonw.exe" : "python.exe"));
        if (!File.Exists(py)) return 22;
        string pasta = cfg.ContainsKey("pasta_trabalho") && cfg["pasta_trabalho"].Length > 0
            ? Path.Combine(raiz, cfg["pasta_trabalho"].Replace('/', '\\')) : Path.GetDirectoryName(entrada);

        StringBuilder linhaCmd = new StringBuilder("-X utf8 ");
        if (cfg.ContainsKey("modulo") && cfg["modulo"].Length > 0) linhaCmd.Append("-m ").Append(cfg["modulo"]);
        else linhaCmd.Append(Aspas(entrada));
        if (cfg.ContainsKey("argumentos") && cfg["argumentos"].Length > 0) linhaCmd.Append(' ').Append(cfg["argumentos"]);
        foreach (string a in args) linhaCmd.Append(' ').Append(Aspas(a));

        ProcessStartInfo psi = new ProcessStartInfo(py, linhaCmd.ToString());
        psi.UseShellExecute = false;
        psi.WorkingDirectory = pasta;
        psi.EnvironmentVariables["PYTHONNOUSERSITE"] = "1";
        psi.EnvironmentVariables["PYTHONUTF8"] = "1";
        psi.EnvironmentVariables["PYTHONHOME"] = Path.Combine(raiz, "python");
        psi.EnvironmentVariables.Remove("PYTHONPATH");
        string logDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            cfg.ContainsKey("nome") ? cfg["nome"] : "Programa");
        StreamWriter log = null;
        if (janela)
        {
            try { Directory.CreateDirectory(logDir); log = new StreamWriter(Path.Combine(logDir, "erros.log"), false, new UTF8Encoding(false)); log.AutoFlush = true; }
            catch (Exception) { log = null; }
            psi.RedirectStandardError = log != null;
        }
        Process p = Process.Start(psi);
        if (log != null)
        {
            p.ErrorDataReceived += delegate(object s, DataReceivedEventArgs e) { if (e.Data != null) { lock (log) { log.WriteLine(e.Data); } } };
            p.BeginErrorReadLine();
        }
        p.WaitForExit();
        int codigo = p.ExitCode;
        if (log != null) { lock (log) { log.Flush(); log.Close(); } }
        return codigo;
    }
}
