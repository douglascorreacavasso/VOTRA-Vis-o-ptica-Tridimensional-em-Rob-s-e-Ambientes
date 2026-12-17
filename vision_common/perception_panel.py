"""Explicit desktop lifecycle for authenticated local perception services."""
import importlib
import secrets
import threading

MODULES={"OTA":"ota.perception_sdk","OCROTA":"perception_sdk","VOTRA":"votra.perception_sdk"}

class LocalService:
    def __init__(self,project):
        if project not in MODULES:raise ValueError("Unknown project")
        self.sdk=importlib.import_module(MODULES[project])
        self.server=None;self.thread=None;self.token=None
    @property
    def running(self):return self.server is not None
    def start(self,port=None):
        if self.running:raise RuntimeError("Service already started")
        port=self.sdk.DEFAULT_PORT if port is None else port
        token=secrets.token_urlsafe(32)
        server=self.sdk.make_server(token,port)
        worker=threading.Thread(target=server.serve_forever,kwargs={"poll_interval":.1},daemon=True)
        try:worker.start()
        except BaseException:server.server_close();raise
        self.server=server;self.thread=worker;self.token=token
        return server.server_port
    def capabilities(self):
        if not self.running:raise RuntimeError("Service stopped")
        return self.sdk.call(self.server.server_port,self.token,"capabilities",{},timeout=5)["result"]
    def stop(self):
        if not self.running:return
        server,worker=self.server,self.thread
        try:server.shutdown();worker.join(6)
        finally:
            server.server_close();self.server=None;self.thread=None;self.token=None

def open_panel(parent,project,*,test_port=None):
    import tkinter as tk
    from tkinter import ttk,messagebox
    service=LocalService(project)
    win=tk.Toplevel(parent);win.title(project+" — API local");win.transient(parent);win.geometry("560x400")
    panel=ttk.Frame(win,padding=16);panel.pack(fill="both",expand=True)
    ttk.Label(panel,text="INTEGRAÇÃO PERCEPTIVA LOCAL",font=("TkDefaultFont",13,"bold")).pack(anchor="w")
    ttk.Label(panel,text="Serviço desligado por padrão. Inicie somente quando outro programa precisar acessar o motor. O token dura apenas esta sessão.",wraplength=510).pack(anchor="w",pady=8)
    status=tk.StringVar(value="Desligado")
    ttk.Label(panel,textvariable=status).pack(anchor="w")
    endpoint=tk.StringVar(value="127.0.0.1:"+str(service.sdk.DEFAULT_PORT))
    ttk.Label(panel,textvariable=endpoint).pack(anchor="w")
    details=tk.Text(panel,height=7,width=45,state="disabled",wrap="word");details.pack(fill="both",expand=True,pady=6)
    def set_details(value):
        details.configure(state="normal");details.delete("1.0","end");details.insert("end",value);details.configure(state="disabled")
    def refresh():
        active=service.running
        start_button.configure(state="disabled" if active else "normal")
        stop_button.configure(state="normal" if active else "disabled")
        copy_button.configure(state="normal" if active else "disabled")
    def start():
        try:
            port=service.start(test_port)
            caps=service.capabilities()
            status.set("Ativo • autenticação obrigatória")
            endpoint.set("http://127.0.0.1:"+str(port)+"/v1/invoke")
            set_details("Operações disponíveis:\n"+"\n".join(caps["operations"]))
        except Exception as exc:
            service.stop();status.set("Falha ao iniciar")
            set_details("Porta ocupada ou motor indisponível. Nenhum serviço foi mantido.")
            if test_port is not None:raise
        finally:refresh()
    def stop():
        service.stop();status.set("Desligado");set_details("Token da sessão invalidado.");refresh()
    def copy():
        if service.running:
            win.clipboard_clear();win.clipboard_append(service.token)
            status.set("Ativo • token copiado; compartilhe apenas com aplicativo autorizado")
    bar=ttk.Frame(panel);bar.pack(fill="x")
    start_button=ttk.Button(bar,text="Iniciar API",command=start);start_button.pack(side="left")
    stop_button=ttk.Button(bar,text="Parar API",command=stop);stop_button.pack(side="left",padx=6)
    copy_button=ttk.Button(bar,text="Copiar token",command=copy);copy_button.pack(side="left")
    def close():
        try:stop()
        finally:win.destroy()
    win.protocol("WM_DELETE_WINDOW",close)
    # Do not retain the service if the parent window is destroyed by the host.
    win.bind("<Destroy>",lambda e:service.stop() if e.widget is win else None,add="+")
    refresh()
    if test_port is not None:
        start();assert service.running and service.capabilities()["engine"]==project.lower()
        stop();assert not service.running and service.token is None
    return win
