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
    p.add_argument("--smoke-tools",action="store_true");p.add_argument("--smoke-gui",action="store_true");p.add_argument("--smoke-media",action="store_true")
    a=p.parse_args();path,c=config(a.config)
    if a.smoke_tools:smoke(c);return
    import tkinter as tk
    from tkinter import ttk,messagebox,filedialog
    root=tk.Tk();root.title(c["project"]+" | Visão local");root.geometry("1080x790");root.minsize(800,620)
    from PIL import Image, ImageTk, ImageOps
    accent={"OTA":"#56dbff","OCROTA":"#67efb1","VOTRA":"#c4a6ff"}[c["project"]]
    bg="#101b2b";card="#1b2c40";fg="#edf5ff"
    root.configure(bg=bg);style=ttk.Style(root);style.theme_use("clam")
    style.configure(".",background=bg,foreground=fg,font=("TkDefaultFont",10))
    style.configure("TFrame",background=bg)
    style.configure("TLabel",background=bg,foreground=fg)
    style.configure("TButton",background=card,foreground=fg,padding=7)
    style.map("TButton",background=[("active","#30465d"),("disabled","#172331")])
    style.configure("Accent.TButton",background=accent,foreground="#08121e",padding=8)
    style.map("Accent.TButton",background=[("active","#b2e8ff")])
    style.configure("TCombobox",fieldbackground=card,foreground=fg,background=card)
    style.map("TCombobox",fieldbackground=[("readonly",card)],foreground=[("readonly",fg)])
    style.configure("TCheckbutton",background=bg,foreground=fg)
    style.map("TCheckbutton",background=[("active",card)])
    style.configure("Horizontal.TProgressbar",background=accent,troughcolor=card)
    root.option_add("*TCombobox*Listbox.background",card)
    root.option_add("*TCombobox*Listbox.foreground",fg)
    root.option_add("*TCombobox*Listbox.selectBackground","#35546c")
    frame=ttk.Frame(root,padding=18);frame.pack(fill="both",expand=True)
    ttk.Label(frame,text=c["project"]+" — laboratório visual",font=("TkDefaultFont",18,"bold")).pack(anchor="w")
    ttk.Label(frame,text="Ferramentas locais • argumentos explícitos • nenhum sensor inicia automaticamente").pack(anchor="w",pady=6)
    selected=tk.StringVar(value=next(iter(c["tools"])))
    combo=ttk.Combobox(frame,textvariable=selected,values=list(c["tools"]),state="readonly");combo.pack(fill="x")
    ttk.Label(frame,text='Argumentos em lista JSON (ex.: ["imagem.png", "--out", "resultado.json"]). Use Ajuda para consultar opções.').pack(anchor="w",pady=5)
    entry=tk.Text(frame,height=3,bg=card,fg=fg,insertbackground=fg,relief="flat");entry.insert("1.0","[]");entry.pack(fill="x")
    status=tk.StringVar(value="Pronto");ttk.Label(frame,textvariable=status).pack(anchor="w",pady=5)
    progress_label=tk.StringVar(value="Nenhuma mineração ativa")
    ttk.Label(frame,textvariable=progress_label,foreground=accent).pack(anchor="w",pady=(6,2))
    progress_value=tk.DoubleVar(value=0)
    ttk.Progressbar(frame,variable=progress_value,maximum=100).pack(fill="x",pady=(0,8))
    result_panel=ttk.Frame(frame);result_panel.pack(fill="both",expand=True)
    result_panel.columnconfigure(0,weight=1);result_panel.columnconfigure(1,weight=1);result_panel.rowconfigure(1,weight=1)
    ttk.Label(result_panel,text="Última evidência visual",foreground=accent).grid(row=0,column=0,sticky="w")
    ttk.Label(result_panel,text="Último trecho transcrito / OCR",foreground=accent).grid(row=0,column=1,sticky="w",padx=12)
    preview=ttk.Label(result_panel,text="As imagens aparecerão durante a mineração.",anchor="center")
    preview.grid(row=1,column=0,sticky="nsew",pady=5)
    live=tk.Text(result_panel,height=8,wrap="word",state="disabled",bg=card,fg=fg,relief="flat")
    live.grid(row=1,column=1,sticky="nsew",padx=(12,0),pady=5)
    ttk.Label(frame,text="Registro de execução").pack(anchor="w",pady=(5,0))
    log=tk.Text(frame,height=5,wrap="word",state="disabled",bg=card,fg=fg,relief="flat");log.pack(fill="x")
    state={"proc":None,"file":None,"selection":None,"output":None,"preview_path":None,"preview_image":None,"last_progress":None}
    def refresh_progress():
        if state["output"] is None:return
        base=Path(state["output"])
        try:r=json.loads((base/"progress.json").read_text(encoding="utf-8"))
        except (OSError,ValueError):return
        if r==state["last_progress"]:return
        state["last_progress"]=r
        progress_value.set(float(r["percent"]))
        stages={"preparing":"Preparando","reading":"Lendo arquivo","visual":"Análise visual","speech":"Transcrevendo áudio","document":"Montando documento","item_finished":"Arquivo finalizado","finished":"Lote encerrado"}
        progress_label.set(f"{r['percent']:.0f}% dos arquivos finalizados • {r['finished']}/{r['total']} • {stages.get(r['stage'],r['stage'])} • {r.get('source','')}")
        if "preview" in r:
            p=(base/r["preview"]).resolve()
            if p.is_relative_to(base.resolve()) and p.is_file() and p!=state["preview_path"]:
                try:
                    with Image.open(p) as im:thumb=ImageOps.contain(im.convert("RGB"),(460,250))
                    state["preview_image"]=ImageTk.PhotoImage(thumb);state["preview_path"]=p
                    preview.configure(image=state["preview_image"],text="")
                except (OSError,ValueError):pass
        if r["stage"]=="reading":
            preview.configure(image="",text="Aguardando imagem");state["preview_path"]=None;state["preview_image"]=None
            live.configure(state="normal");live.delete("1.0","end");live.configure(state="disabled")
        txt=r.get("transcript") or r.get("ocr")
        if txt:
            live.configure(state="normal");live.delete("1.0","end")
            live.insert("end",f"{'Fala' if r.get('transcript') else 'OCR'} • {r.get('speech_time_s' if r.get('transcript') else 'preview_time_s',0):.2f} s\n\n"+txt)
            live.configure(state="disabled")
    def open_output():
        p=state["output"]
        if p is None or not Path(p).is_dir():messagebox.showinfo("Resultados","Ainda não há uma pasta de resultados.");return
        try:
            if os.name=="nt":os.startfile(str(p))
            elif sys.platform=="darwin":subprocess.Popen(["open",str(p)])
            else:subprocess.Popen(["xdg-open",str(p)])
        except OSError as exc:messagebox.showerror("Resultados",str(exc))
    def show(t):
        log.configure(state="normal");log.delete("1.0","end");log.insert("end",t);log.configure(state="disabled")
    def poll():
        proc=state["proc"]
        if proc is None:return
        rc=proc.poll()
        f=state["file"];f.seek(0,2);f.seek(max(0,f.tell()-24000));show(f.read().decode("utf-8",errors="replace"))
        refresh_progress()
        if rc is None:root.after(250,poll);return
        f.close()
        if state["selection"] is not None:
            Path(state["selection"]).unlink(missing_ok=True)
        state.update(proc=None,file=None,selection=None);status.set("Concluído" if rc==0 else "Concluído com ressalvas — consulte o manifesto" if rc==2 and state["output"] else "Interrompido ou falha — código "+str(rc))
    def launch(help_only=False,explicit_args=None,selection=None,output=None):
        if state["proc"] is not None:return
        try:
            args=explicit_args if explicit_args is not None else ["--help"] if help_only else json.loads(entry.get("1.0","end"))
            cmd=command(c,selected.get(),args)
            if explicit_args is None and not help_only and not messagebox.askyesno("Executar localmente","Confirma executar a ferramenta com estes argumentos?"):return
            f=tempfile.TemporaryFile()
            try:proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,shell=False,cwd=Path.home())
            except Exception:f.close();raise
            state.update(proc=proc,file=f,selection=selection,output=output,last_progress=None,preview_path=None,preview_image=None)
            if output is not None:
                progress_value.set(0);progress_label.set("Preparando mineração...");preview.configure(image="",text="Aguardando imagem")
                live.configure(state="normal");live.delete("1.0","end");live.configure(state="disabled")
            status.set("Executando");poll()
        except Exception as exc:
            if selection:Path(selection).unlink(missing_ok=True)
            messagebox.showerror("Erro",str(exc))
    buttons=ttk.Frame(frame);buttons.pack(fill="x",pady=8)
    ttk.Button(buttons,text="Ajuda",command=lambda:launch(True)).pack(side="left")
    ttk.Button(buttons,text="Executar",command=launch).pack(side="left",padx=8)
    def media_dialog(test_file=None,test_dest=None):
        if state["proc"] is not None:return
        win=tk.Toplevel(root);win.title("Processar vídeos e fotos");win.geometry("850x540");win.transient(root);win.configure(bg=bg);win.grab_set()
        panel=ttk.Frame(win,padding=14);panel.pack(fill="both",expand=True)
        ttk.Label(panel,text="Mineração de aulas, vídeos e fotos",font=("TkDefaultFont",15,"bold")).pack(anchor="w")
        ttk.Label(panel,text="Adicione quantas pastas e grupos de arquivos desejar. Pastas são lidas recursivamente.",wraplength=690).pack(anchor="w",pady=5)
        items=[]
        selection_panel=ttk.Frame(panel);selection_panel.pack(fill="both",expand=True)
        listing=tk.Listbox(selection_panel,height=9,selectmode="extended",bg=card,fg=fg,selectbackground="#35546c",relief="flat")
        listing.pack(side="left",fill="both",expand=True)
        thumb=ttk.Label(selection_panel,text="Selecione um arquivo\npara pré-visualizar",anchor="center",width=30)
        thumb.pack(side="right",fill="both",padx=(12,0))
        count=tk.StringVar(value="0 itens selecionados")
        ttk.Label(panel,textvariable=count,foreground=accent).pack(anchor="w",pady=3)
        def show_thumbnail(_=None):
            sel=listing.curselection()
            if not sel:return
            p=Path(items[sel[0]])
            try:
                if p.is_dir():thumb.configure(image="",text="Pasta • leitura recursiva");return
                from .media_mining import PHOTOS,video_frames
                if p.suffix.lower() in PHOTOS:
                    with Image.open(p) as im:img=ImageOps.contain(ImageOps.exif_transpose(im).convert("RGB"),(230,150))
                else:
                    gen=video_frames(p,1.)
                    try:_,arr=next(gen)
                    finally:gen.close()
                    img=ImageOps.contain(Image.fromarray(arr[:,:,::-1]),(230,150))
                thumb.image=ImageTk.PhotoImage(img);thumb.configure(image=thumb.image,text="")
            except Exception:thumb.configure(image="",text="Prévia indisponível")
        listing.bind("<<ListboxSelect>>",show_thumbnail)
        bar=ttk.Frame(panel);bar.pack(fill="x",pady=6)
        def add(values):
            for v in values:
                if v and v not in items:items.append(v);listing.insert("end",v)
            count.set(f"{len(items)} itens na seleção (pastas expandidas ao iniciar)")
        ttk.Button(bar,text="Adicionar arquivos",command=lambda:add(filedialog.askopenfilenames(parent=win,title="Fotos e vídeos",filetypes=[("Mídia","*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp *.mp4 *.mkv *.mov *.avi *.webm *.m4v *.mpeg *.mpg *.wmv *.ts"),("Todos","*")]))).pack(side="left")
        ttk.Button(bar,text="Adicionar pasta",command=lambda:add([filedialog.askdirectory(parent=win)])).pack(side="left",padx=5)
        def remove():
            for i in reversed(listing.curselection()):items.pop(i);listing.delete(i)
            count.set(f"{len(items)} itens na seleção");thumb.configure(image="",text="Selecione um arquivo")
        ttk.Button(bar,text="Remover selecionados",command=remove).pack(side="left")
        opts=ttk.Frame(panel);opts.pack(fill="x")
        lang=tk.StringVar(value="pt");ocr_lang=tk.StringVar(value="por+eng");model=tk.StringVar(value="small")
        ttk.Label(opts,text="Fala").pack(side="left");ttk.Combobox(opts,textvariable=lang,values=["pt","auto","en","es"],width=6,state="readonly").pack(side="left",padx=4)
        ttk.Label(opts,text="OCR").pack(side="left");ttk.Entry(opts,textvariable=ocr_lang,width=10).pack(side="left",padx=4)
        ttk.Label(opts,text="Modelo").pack(side="left");ttk.Combobox(opts,textvariable=model,values=["tiny","base","small","medium"],width=9,state="readonly").pack(side="left",padx=4)
        only=tk.BooleanVar(value=False);download=tk.BooleanVar(value=False)
        device=tk.StringVar(value="cpu")
        ttk.Label(opts,text="Processador").pack(side="left",padx=4);ttk.Combobox(opts,textvariable=device,values=["cpu","cuda"],width=6,state="readonly").pack(side="left")
        ttk.Checkbutton(panel,text="Somente análise visual (sem transcrição)",variable=only).pack(anchor="w")
        ttk.Checkbutton(panel,text="Autorizar baixar modelo Whisper, se necessário (não envia mídia)",variable=download).pack(anchor="w")
        def start():
            if not items:messagebox.showwarning("Seleção","Adicione arquivos ou pastas.",parent=win);return
            dest=str(test_dest) if test_dest is not None else filedialog.askdirectory(parent=win,title="Pasta onde será criada a mineração")
            if not dest:return
            from datetime import datetime
            out=Path(dest)/("Mineracao-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
            if test_dest is None and not messagebox.askyesno("Autorizar","Processar localmente os arquivos selecionados e salvar transcrição, imagens e JSON? Use apenas conteúdo autorizado.",parent=win):return
            fd,name=tempfile.mkstemp(prefix="vision-media-",suffix=".json")
            with os.fdopen(fd,"w",encoding="utf-8") as f:json.dump(items,f,ensure_ascii=False)
            args=["--input-list",name,"--out",str(out),"--language",lang.get(),"--ocr-language",ocr_lang.get(),"--model",model.get(),"--device",device.get(),"--consent"]
            if only.get():args.append("--visual-only")
            if download.get():args.append("--download-model")
            selected.set(next(k for k,v in c["tools"].items() if v=="vision_common.media_mining"))
            win.destroy();launch(explicit_args=args,selection=name,output=out)
        start_button=ttk.Button(panel,text="Iniciar mineração e gerar documentos",command=start,style="Accent.TButton");start_button.pack(anchor="e",pady=10)
        if test_file is not None:
            add([str(test_file)]);listing.selection_set(0);show_thumbnail();assert thumb.cget("image")
            only.set(True);win.update_idletasks();start_button.invoke()
        return win
    if "vision_common.media_mining" in c["tools"].values():
        media_button=ttk.Button(buttons,text="Processar vídeos e fotos",command=media_dialog,style="Accent.TButton");media_button.pack(side="left",padx=10)
    ttk.Button(buttons,text="Abrir resultados",command=open_output).pack(side="left",padx=5)
    def cancel():
        if state["proc"] is not None:state["proc"].terminate()
    ttk.Button(buttons,text="Interromper",command=cancel).pack(side="left")
    def close():
        if state["proc"] is not None:
            messagebox.showinfo("Execução ativa","Interrompa ou aguarde a ferramenta antes de fechar.");return
        root.destroy()
    root.protocol("WM_DELETE_WINDOW",close)
    if a.smoke_media:
        import time
        try:
            with tempfile.TemporaryDirectory(prefix="vision-gui-test-") as tmp:
                p=Path(tmp)/"foto.png";Image.new("RGB",(120,80),"white").save(p)
                root.update_idletasks();root.update();media_dialog(test_file=p,test_dest=tmp)
                deadline=time.monotonic()+120
                while state["proc"] is not None and time.monotonic()<deadline:
                    root.update();time.sleep(.05)
                assert state["proc"] is None,"Mining did not finish"
                refresh_progress();root.update_idletasks()
                assert progress_value.get()==100 and state["preview_image"] is not None
                assert (Path(state["output"])/"000001"/"aula.docx").is_file()
                print("GUI media selection, processing, preview and DOCX: PASS",flush=True)
        finally:root.destroy()
    elif a.smoke_gui:
        try:
            root.update_idletasks();root.update();assert combo.winfo_ismapped()
            if "vision_common.media_mining" in c["tools"].values():
                assert media_button.winfo_ismapped()
                win=media_dialog();root.update_idletasks();root.update();assert win.winfo_ismapped()
                win.destroy()
            print("GUI criada e diálogo de mineração aberto:",c["project"],flush=True)
        finally:root.destroy()
    else:root.mainloop()
if __name__=="__main__":main()
