"""Create the desktop shortcut for the RAGAS demo (custom icon + target bat)."""
from win32com.client import Dispatch

ws = Dispatch("WScript.Shell")
lnk = ws.CreateShortcut(r"C:\Users\ZHANGCONG\Desktop\RAGAS_Demo.lnk")
lnk.TargetPath = r"D:\AICode\ragas-demo\rag_eval_demo\rag_eval\start_demo.bat"
lnk.WorkingDirectory = r"D:\AICode\ragas-demo\rag_eval_demo\rag_eval"
lnk.IconLocation = r"D:\AICode\ragas-demo\ragas-demo.ico,0"
lnk.Description = "Start RAGAS demo server (127.0.0.1:7860)"
lnk.WindowStyle = 1
lnk.Save()
print("shortcut created:", lnk.TargetPath)
