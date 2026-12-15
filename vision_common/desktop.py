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
    from tkinter import ttk,messagebox,filedialog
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
    state={"proc":None,"file":None,"selection":None}
    def show(t):
        log.configure(state="normal");log.delete("1.0","end");log.insert("end",t);log.configure(state="disabled")
    def poll():
        proc=state["proc"]
        if proc is None:return
        rc=proc.poll()
        f=state["file"];f.seek(0,2);f.seek(max(0,f.tell()-24000));show(f.read().decode("utf-8",errors="replace"))
        if rc is None:root.after(250,poll);return
        f.close()
        if state["selection"] is not None:
            Path(state["selection"]).unlink(missing_ok=True)
        state.update(proc=None,file=None,selection=None);status.set("Concluído" if rc==0 else "Falha — código "+str(rc))
    def launch(help_only=False,explicit_args=None,selection=None):
        if state["proc"] is not None:return
        try:
            args=explicit_args if explicit_args is not None else ["--help"] if help_only else json.loads(entry.get("1.0","end"))
            cmd=command(c,selected.get(),args)
            if explicit_args is None and not help_only and not messagebox.askyesno("Executar localmente","Confirma executar a ferramenta com estes argumentos?"):return
            f=tempfile.TemporaryFile()
            try:proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,shell=False,cwd=Path.home())
            except Exception:f.close();raise
            state.update(proc=proc,file=f,selection=selection);status.set("Executando");poll()
        except Exception as exc:
            if selection:Path(selection).unlink(missing_ok=True)
            messagebox.showerror("Erro",str(exc))
    buttons=ttk.Frame(frame);buttons.pack(fill="x",pady=8)
    ttk.Button(buttons,text="Ajuda",command=lambda:launch(True)).pack(side="left")
    ttk.Button(buttons,text="Executar",command=launch).pack(side="left",padx=8)
    def media_dialog():
        if state["proc"] is not None:return
        win=tk.Toplevel(root);win.title("Processar vídeos e fotos");win.geometry("760x490");win.transient(root)
        panel=ttk.Frame(win,padding=14);panel.pack(fill="both",expand=True)
        ttk.Label(panel,text="Mineração de aulas, vídeos e fotos",font=("TkDefaultFont",15,"bold")).pack(anchor="w")
        ttk.Label(panel,text="Adicione quantas pastas e grupos de arquivos desejar. Pastas são lidas recursivamente.",wraplength=690).pack(anchor="w",pady=5)
        items=[];listing=tk.Listbox(panel,height=9,selectmode="extended");listing.pack(fill="both",expand=True)
        bar=ttk.Frame(panel);bar.pack(fill="x",pady=6)
        def add(values):
            for v in values:
                if v and v not in items:items.append(v);listing.insert("end",v)
        ttk.Button(bar,text="Adicionar arquivos",command=lambda:add(filedialog.askopenfilenames(parent=win,title="Fotos e vídeos",filetypes=[("Mídia","*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp *.mp4 *.mkv *.mov *.avi *.webm *.m4v *.mpeg *.mpg *.wmv *.ts"),("Todos","*")]))).pack(side="left")
        ttk.Button(bar,text="Adicionar pasta",command=lambda:add([filedialog.askdirectory(parent=win)])).pack(side="left",padx=5)
        def remove():
            for i in reversed(listing.curselection()):items.pop(i);listing.delete(i)
        ttk.Button(bar,text="Remover selecionados",command=remove).pack(side="left")
        opts=ttk.Frame(panel);opts.pack(fill="x")
        lang=tk.StringVar(value="pt");ocr_lang=tk.StringVar(value="por+eng");model=tk.StringVar(value="small")
        ttk.Label(opts,text="Fala").pack(side="left");ttk.Combobox(opts,textvariable=lang,values=["pt","auto","en","es"],width=6,state="readonly").pack(side="left",padx=4)
        ttk.Label(opts,text="OCR").pack(side="left");ttk.Entry(opts,textvariable=ocr_lang,width=10).pack(side="left",padx=4)
        ttk.Label(opts,text="Modelo").pack(side="left");ttk.Combobox(opts,textvariable=model,values=["tiny","base","small","medium"],width=9,state="readonly").pack(side="left",padx=4)
        only=tk.BooleanVar(value=False);download=tk.BooleanVar(value=False)
        ttk.Checkbutton(panel,text="Somente análise visual (sem transcrição)",variable=only).pack(anchor="w")
        ttk.Checkbutton(panel,text="Autorizar baixar modelo Whisper, se necessário (não envia mídia)",variable=download).pack(anchor="w")
        def start():
            if not items:messagebox.showwarning("Seleção","Adicione arquivos ou pastas.",parent=win);return
            dest=filedialog.askdirectory(parent=win,title="Pasta onde será criada a mineração")
            if not dest:return
            from datetime import datetime
            out=Path(dest)/("Mineracao-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
            if not messagebox.askyesno("Autorizar","Processar localmente os arquivos selecionados e salvar transcrição, imagens e JSON? Use apenas conteúdo autorizado.",parent=win):return
            fd,name=tempfile.mkstemp(prefix="vision-media-",suffix=".json")
            with os.fdopen(fd,"w",encoding="utf-8") as f:json.dump(items,f,ensure_ascii=False)
            args=["--input-list",name,"--out",str(out),"--language",lang.get(),"--ocr-language",ocr_lang.get(),"--model",model.get(),"--consent"]
            if only.get():args.append("--visual-only")
            if download.get():args.append("--download-model")
            selected.set(next(k for k,v in c["tools"].items() if v=="vision_common.media_mining"))
            win.destroy();launch(explicit_args=args,selection=name)
        ttk.Button(panel,text="Iniciar mineração e gerar documentos",command=start).pack(anchor="e",pady=10)
    if "vision_common.media_mining" in c["tools"].values():
        media_button=ttk.Button(buttons,text="Processar vídeos e fotos",command=media_dialog);media_button.pack(side="left",padx=10)
    def cancel():
        if state["proc"] is not None:state["proc"].terminate()
    ttk.Button(buttons,text="Interromper",command=cancel).pack(side="left")
    def close():
        if state["proc"] is not None:
            messagebox.showinfo("Execução ativa","Interrompa ou aguarde a ferramenta antes de fechar.");return
        root.destroy()
    root.protocol("WM_DELETE_WINDOW",close)
    if a.smoke_gui:
        try:root.update_idletasks();root.update();assert combo.winfo_ismapped();assert "vision_common.media_mining" not in c["tools"].values() or media_button.winfo_ismapped();print("GUI criada:",c["project"],flush=True)
        finally:root.destroy()
    else:root.mainloop()
if __name__=="__main__":main()
