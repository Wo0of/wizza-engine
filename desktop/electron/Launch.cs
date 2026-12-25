using System;
using System.IO;
using System.Diagnostics;
using System.Windows.Forms;
static class Launch {
    [STAThread] static void Main() {
        string dir=AppDomain.CurrentDomain.BaseDirectory;
#if ROOT
        dir=Path.Combine(dir,"desktop","electron");
#endif
        string exe=Path.Combine(dir,@"node_modules\electron\dist\electron.exe");
        string arguments=".";
#if DEV
        arguments+=" --dev";
#endif
        try {
            if (!File.Exists(exe)) throw new FileNotFoundException("Run build.ps1 in the Electron folder to restore the runtime.");
            var info=new ProcessStartInfo(exe,arguments){WorkingDirectory=dir,UseShellExecute=false,CreateNoWindow=true};
            info.EnvironmentVariables.Remove("ELECTRON_RUN_AS_NODE");
            Process.Start(info);
        } catch(Exception e) {MessageBox.Show(e.Message,"Wizza Desktop");}
    }
}