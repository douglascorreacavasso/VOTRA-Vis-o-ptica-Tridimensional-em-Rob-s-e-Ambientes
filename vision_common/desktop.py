"""Local tool launcher: explicit arguments, no shell, no automatic capture."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

def config(path):
    p=Path(path).resolve();c=json.loads(p.read_text(encoding="utf-8"))
    if c["project"] not in ("OTA","OCROTA","VOTRA") or not c["tools"]:raise ValueError("Invalid desktop configuration")
    return p,c

def command(c,name,args):
    if name not in c["tools"] or not isinstance(args,list) or any(not isinstance(x,str) or "\x00" in x for x in args):raise ValueError("Choose a listed tool and JSON array of string arguments")
    module=c["tools"][name]
    if getattr(sys,"frozen",False):return [sys.executable,"--tool",module,*args]
    return [sys.executable,"-m",module,*args]

def smoke(c):
    for name in c["tools"]:
        result=subprocess.run(command(c,name,["--help"]),capture_output=True,text=True,timeout=45)
        if result.returncode:raise RuntimeError(name+": "+result.stderr[-2000:])
        print("Help OK:",name,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--config",required=True)
    p.add_argument("--smoke-tools",action="store_true");p.add_argument("--smoke-gui",action="store_true")
    a=p.parse_args();path,c=config(a.config)
    if a.smoke_tools:smoke(c);return
    import tkinter as tk
    from tkinter import ttk,messagebox
    root=tk.Tk();root.title(c["project"]+" | Visão local");root.geometry("920x690");root.minsize(700,520)
    frame=ttk.Frame(root,padding=18);frame.pack(fill="both",expand=True)
    ttk.Label(frame,text=c["project"]+" — laboratório visual",font=("TkDefaultFont",18,"bold")).pack(anchor="w")
    ttk.Label(frame,text="Ferramentas locais • argumentos explícitos • nenhum sensor inicia automaticamente").pack(anchor="w",pady=6)
    selected=tk.StringVar(value=next(iter(c["tools"])))
    combo=ttk.Combobox(frame,textvariable=selected,values=list(c["tools"]),state="readonly");combo.pack(fill="x")
    ttk.Label(frame,text='Argumentos em lista JSON (ex.: ["imagem.png", "--out", "resultado.json"]). Use Ajuda para consultar opções.').pack(anchor="w",pady=5)
    entry=tk.Text(frame,height=5);entry.insert("1.0","[]");entry.pack(fill="x")
    status=tk.StringVar(value="Pronto");ttk.Label(frame,textvariable=status).pack(anchor="w",pady=5)
    log=tk.Text(frame,height=16,wrap="word",state="disabled");log.pack(fill="both",expand=True)
    state={"proc":None,"file":None}
    def show(t):
        log.configure(state="normal");log.delete("1.0","end");log.insert("end",t);log.configure(state="disabled")
    def poll():
        proc=state["proc"]
        if proc is None:return
        rc=proc.poll()
        f=state["file"];f.seek(0,2);f.seek(max(0,f.tell()-24000));show(f.read().decode("utf-8",errors="replace"))
        if rc is None:root.after(250,poll);return
        f.close();state.update(proc=None,file=None);status.set("Concluído" if rc==0 else "Falha — código "+str(rc))
    def launch(help_only=False):
        if state["proc"] is not None:return
        try:
            args=["--help"] if help_only else json.loads(entry.get("1.0","end"))
            cmd=command(c,selected.get(),args)
            if not help_only and not messagebox.askyesno("Executar localmente","Confirma executar a ferramenta com estes argumentos?"):return
            f=tempfile.TemporaryFile()
            try:proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,shell=False,cwd=Path.home())
            except Exception:f.close();raise
            state.update(proc=proc,file=f);status.set("Executando");poll()
        except Exception as exc:messagebox.showerror("Erro",str(exc))
    buttons=ttk.Frame(frame);buttons.pack(fill="x",pady=8)
    ttk.Button(buttons,text="Ajuda",command=lambda:launch(True)).pack(side="left")
    ttk.Button(buttons,text="Executar",command=launch).pack(side="left",padx=8)
    def cancel():
        if state["proc"] is not None:state["proc"].terminate()
    ttk.Button(buttons,text="Interromper",command=cancel).pack(side="left")
    def close():
        if state["proc"] is not None:
            messagebox.showinfo("Execução ativa","Interrompa ou aguarde a ferramenta antes de fechar.");return
        root.destroy()
    root.protocol("WM_DELETE_WINDOW",close)
    if a.smoke_gui:
        try:root.update_idletasks();root.update();assert combo.winfo_ismapped();print("GUI criada:",c["project"],flush=True)
        finally:root.destroy()
    else:root.mainloop()
if __name__=="__main__":main()
