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
    p.add_argument("--smoke-tools",action="store_true");p.add_argument("--smoke-gui",action="store_true");p.add_argument("--smoke-media",action="store_true");p.add_argument("--screenshots-dir",help="Capture actual smoke-test windows (Linux display)")
    a=p.parse_args();path,c=config(a.config)
    if a.smoke_tools:smoke(c);return
    import tkinter as tk
    from tkinter import ttk,messagebox,filedialog
    from .branding import profile,icon
    theme=profile(c["project"]);os.environ["VISION_PROJECT"]=c["project"]
    root=tk.Tk();root.title(theme["title"]);root.geometry(f"{min(1240,root.winfo_screenwidth()-48)}x{min(850,root.winfo_screenheight()-96)}");root.minsize(800,600)
    from PIL import Image, ImageOps
    import base64,io
    def tk_image(im):
        # Tk 8.6 decodes PNG natively: avoids the platform-specific PIL._tkinter_finder in frozen builds.
        buf=io.BytesIO();im.save(buf,format="PNG")
        return tk.PhotoImage(data=base64.b64encode(buf.getvalue()).decode("ascii"),format="png")
    brand_icon=tk_image(icon(c["project"],64));root.iconphoto(True,brand_icon)
    accent=theme["accent"];bg=theme["bg"];card=theme["card"];fg=theme["fg"];muted=theme["muted"]
    root.configure(bg=bg);style=ttk.Style(root);style.theme_use("clam")
    style.configure(".",background=bg,foreground=fg,font=("TkDefaultFont",10))
    style.configure("TFrame",background=bg)
    style.configure("TLabel",background=bg,foreground=fg)
    style.configure("TButton",background=card,foreground=fg,padding=7)
    style.map("TButton",background=[("active",theme["panel"]),("disabled",bg)])
    style.configure("Accent.TButton",background=accent,foreground="#08121e",padding=8)
    style.map("Accent.TButton",background=[("active",theme["second"])])
    style.configure("TCombobox",fieldbackground=card,foreground=fg,background=card)
    style.map("TCombobox",fieldbackground=[("readonly",card)],foreground=[("readonly",fg)])
    style.configure("TCheckbutton",background=bg,foreground=fg)
    style.map("TCheckbutton",background=[("active",card)])
    style.configure("Horizontal.TProgressbar",background=accent,troughcolor=card)
    root.option_add("*TCombobox*Listbox.background",card)
    root.option_add("*TCombobox*Listbox.foreground",fg)
    root.option_add("*TCombobox*Listbox.selectBackground","#35546c")
    frame=ttk.Frame(root,padding=20);frame.pack(fill="both",expand=True)
    header=ttk.Frame(frame);header.pack(fill="x",pady=(0,16))
    ttk.Label(header,image=brand_icon).pack(side="left",padx=(0,14))
    brand_text=ttk.Frame(header);brand_text.pack(side="left")
    ttk.Label(brand_text,text=theme["tag"],foreground=accent,font=("TkDefaultFont",10,"bold")).pack(anchor="w")
    ttk.Label(brand_text,text=theme["title"],font=("TkDefaultFont",22,"bold")).pack(anchor="w")
    ttk.Label(brand_text,text=theme["desc"],foreground=muted).pack(anchor="w")
    ttk.Label(header,text="●  MODO LOCAL",foreground=accent).pack(side="right",anchor="n")
    body=ttk.Frame(frame);body.pack(fill="both",expand=True)
    controls=ttk.Frame(body,padding=12);workspace=ttk.Frame(body,padding=12)
    if theme["layout"]=="bench":
        controls.pack(side="top",fill="x");workspace.pack(side="top",fill="both",expand=True)
    elif theme["layout"]=="command":
        controls.pack(side="right",fill="y");workspace.pack(side="left",fill="both",expand=True)
    else:
        controls.pack(side="left",fill="y");workspace.pack(side="right",fill="both",expand=True)
    ttk.Label(controls,text={"sidebar":"01  /  FERRAMENTAS","bench":"01  /  BANCADA DE OPERAÇÕES","command":"01  /  CONTROLE DE MISSÃO"}[theme["layout"]],foreground=accent,font=("TkDefaultFont",11,"bold")).pack(anchor="w",pady=(0,8))
    selected=tk.StringVar(value=next(iter(c["tools"])))
    combo=ttk.Combobox(controls,textvariable=selected,values=list(c["tools"]),state="readonly");combo.pack(fill="x")
    ttk.Label(controls,text='Parâmetros avançados (JSON)',foreground=muted).pack(anchor="w",pady=(10,4))
    entry=tk.Text(controls,height=3,width=30,bg=card,fg=fg,insertbackground=fg,relief="flat");entry.insert("1.0","[]");entry.pack(fill="x")
    status=tk.StringVar(value="Pronto");ttk.Label(workspace,textvariable=status,foreground=accent,font=("TkDefaultFont",14,"bold")).pack(anchor="w",pady=5)
    progress_label=tk.StringVar(value="Nenhuma mineração ativa")
    ttk.Label(workspace,textvariable=progress_label,foreground=accent).pack(anchor="w",pady=(6,2))
    progress_value=tk.DoubleVar(value=0)
    ttk.Progressbar(workspace,variable=progress_value,maximum=100).pack(fill="x",pady=(0,8))
    result_panel=ttk.Frame(workspace);result_panel.pack(fill="both",expand=True)
    stacked=theme["layout"]!="sidebar"
    result_panel.columnconfigure(0,weight=2);result_panel.columnconfigure(1,weight=0 if stacked else 1)
    result_panel.rowconfigure(1,weight=3 if stacked else 1)
    if stacked:result_panel.rowconfigure(3,weight=1)
    ttk.Label(result_panel,text="02  /  EVIDÊNCIA VISUAL",foreground=accent,font=("TkDefaultFont",11,"bold")).grid(row=0,column=0,sticky="w")
    ttk.Label(result_panel,text="03  /  FALA E OCR",foreground=accent,font=("TkDefaultFont",11,"bold")).grid(row=2 if stacked else 0,column=0 if stacked else 1,sticky="w",padx=0 if stacked else 12)
    preview=tk.Label(result_panel,text="Aguardando evidência visual",bg=theme["panel"],fg=muted,anchor="center")
    preview.grid(row=1,column=0,sticky="nsew",pady=5)
    live=tk.Text(result_panel,height=4 if stacked else 8,width=24,wrap="word",state="disabled",bg=card,fg=fg,relief="flat",padx=10,pady=10)
    live.grid(row=3 if stacked else 1,column=0 if stacked else 1,sticky="nsew",padx=0 if stacked else (12,0),pady=5)
    ttk.Label(workspace,text="04  /  REGISTRO DE EXECUÇÃO",foreground=muted).pack(anchor="w",pady=(5,0))
    log=tk.Text(workspace,height=4,wrap="word",state="disabled",bg=card,fg=fg,relief="flat");log.pack(fill="x")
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
                    state["preview_image"]=tk_image(thumb);state["preview_path"]=p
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
    buttons=ttk.Frame(controls);buttons.pack(fill="x",pady=8)
    button_side="left" if theme["layout"]=="bench" else "top"
    ttk.Button(buttons,text="Ajuda",command=lambda:launch(True)).pack(side=button_side,fill="x",pady=3)
    ttk.Button(buttons,text="Executar",command=launch).pack(side=button_side,padx=4,pady=3,fill="x")
    def screenshot(win,name):
        if not a.screenshots_dir:return
        from PIL import ImageGrab
        win.update_idletasks();win.update()
        p=Path(a.screenshots_dir);p.mkdir(parents=True,exist_ok=True)
        x,y=win.winfo_rootx(),win.winfo_rooty()
        ImageGrab.grab(bbox=(x,y,x+win.winfo_width(),y+win.winfo_height())).save(p/(name+".png"))
    def media_dialog(test_file=None,test_dest=None):
        if state["proc"] is not None:return
        win=tk.Toplevel(root);win.title("Processar vídeos e fotos");win.geometry("940x610");win.transient(root);win.configure(bg=bg);win.grab_set();win.iconphoto(True,brand_icon)
        panel=ttk.Frame(win,padding=14);panel.pack(fill="both",expand=True)
        ttk.Label(panel,text=theme["tag"]+"  /  IMPORTAÇÃO",foreground=accent,font=("TkDefaultFont",10,"bold")).pack(anchor="w")
        ttk.Label(panel,text={"OTA":"Central de evidências e aulas","OCROTA":"Bancada de extração multimídia","VOTRA":"Missão de análise de mídia"}[c["project"]],font=("TkDefaultFont",20,"bold")).pack(anchor="w",pady=(0,6))
        ttk.Label(panel,text="Adicione quantas pastas e grupos de arquivos desejar. Pastas são lidas recursivamente.",wraplength=690).pack(anchor="w",pady=5)
        items=[]
        selection_panel=ttk.Frame(panel);selection_panel.pack(fill="both",expand=True)
        listing=tk.Listbox(selection_panel,height=9,selectmode="extended",bg=card,fg=fg,selectbackground="#35546c",relief="flat")
        listing.pack(side="left" if theme["layout"]!="command" else "right",fill="both",expand=True)
        thumb=ttk.Label(selection_panel,text="Selecione um arquivo\npara pré-visualizar",anchor="center",width=30)
        thumb.pack(side="right" if theme["layout"]!="command" else "left",fill="both",padx=12)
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
                thumb.image=tk_image(img);thumb.configure(image=thumb.image,text="")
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
        lang=tk.StringVar(value="pt");ocr_lang=tk.StringVar(value="por+eng");model=tk.StringVar(value="medium")
        ttk.Label(opts,text="Fala").pack(side="left");ttk.Combobox(opts,textvariable=lang,values=["pt","auto","en","es"],width=6,state="readonly").pack(side="left",padx=4)
        ttk.Label(opts,text="OCR").pack(side="left");ttk.Entry(opts,textvariable=ocr_lang,width=10).pack(side="left",padx=4)
        ttk.Label(opts,text="Modelo").pack(side="left");ttk.Combobox(opts,textvariable=model,values=["tiny","base","small","medium","large-v3","large-v3-turbo"],width=17,state="readonly").pack(side="left",padx=4)
        only=tk.BooleanVar(value=False);download=tk.BooleanVar(value=False)
        device=tk.StringVar(value="cpu")
        ttk.Label(opts,text="Processador").pack(side="left",padx=4);ttk.Combobox(opts,textvariable=device,values=["cpu","cuda"],width=6,state="readonly").pack(side="left")
        ttk.Checkbutton(panel,text="Somente análise visual (sem transcrição)",variable=only).pack(anchor="w")
        ttk.Checkbutton(panel,text="Autorizar baixar modelo Whisper, se necessário (não envia mídia)",variable=download).pack(anchor="w")
        def prepare_speech():
            if download.get() and not messagebox.askyesno("Modelo de fala","Baixar os pesos do modelo para o cache compartilhado? Nenhuma mídia será enviada.",parent=win):return
            args=["prepare","--model",model.get(),"--device",device.get()]
            if download.get():args.extend(["--download-model","--consent"])
            selected.set(next(k for k,v in c["tools"].items() if v=="vision_common.speech_setup"))
            win.destroy();launch(explicit_args=args)
        if "vision_common.speech_setup" in c["tools"].values():
            ttk.Button(panel,text="Preparar / verificar motor de transcrição",command=prepare_speech).pack(anchor="w",pady=4)
        def start():
            if not items:messagebox.showwarning("Seleção","Adicione arquivos ou pastas.",parent=win);return
            dest=str(test_dest) if test_dest is not None else filedialog.askdirectory(parent=win,title="Pasta onde será criada a mineração")
            if not dest:return
            from datetime import datetime
            out=Path(dest)/("Mineracao-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
            if test_dest is None and not messagebox.askyesno("Autorizar","Processar localmente os arquivos selecionados e salvar transcrição, imagens e JSON? Use apenas conteúdo autorizado.",parent=win):return
            fd,name=tempfile.mkstemp(prefix="vision-media-",suffix=".json")
            with os.fdopen(fd,"w",encoding="utf-8") as f:json.dump(items,f,ensure_ascii=False)
            args=["--input-list",name,"--out",str(out),"--language",lang.get(),"--ocr-language",ocr_lang.get(),"--model",model.get(),"--device",device.get(),"--project",c["project"],"--consent"]
            if only.get():args.append("--visual-only")
            if download.get():args.append("--download-model")
            selected.set(next(k for k,v in c["tools"].items() if v=="vision_common.media_mining"))
            win.destroy();launch(explicit_args=args,selection=name,output=out)
        start_button=ttk.Button(panel,text="Iniciar mineração e gerar documentos",command=start,style="Accent.TButton");start_button.pack(anchor="e",pady=10)
        if test_file is not None:
            add([str(test_file)]);listing.selection_set(0);show_thumbnail();assert thumb.cget("image")
            only.set(True);win.update_idletasks();screenshot(win,"02-importacao");start_button.invoke()
        return win
    if "vision_common.media_mining" in c["tools"].values():
        media_button=ttk.Button(buttons,text="Processar vídeos e fotos",command=media_dialog,style="Accent.TButton");media_button.pack(side=button_side,padx=4,pady=8,fill="x")
    def recover_dialog():
        if state["proc"] is not None:return
        prior=filedialog.askdirectory(parent=root,title="Pasta do item com checkpoint de fala ou visual")
        if not prior:return
        source=filedialog.askopenfilename(parent=root,title="Vídeo original")
        if not source:return
        dest=filedialog.askdirectory(parent=root,title="Pasta para novo resultado")
        if not dest:return
        from datetime import datetime
        out=Path(dest)/("Recuperacao-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
        if (Path(prior)/"visual-checkpoint.json").is_file():
            reuse=messagebox.askyesnocancel("Recuperar aula","Reutilizar uma transcrição anterior válida? Sim: reutilizar; Não: transcrever novamente (medium/CPU em cache).")
            if reuse is None:return
            extra=["--reuse-speech"] if reuse else []
        else:
            if not messagebox.askyesno("Recuperar aula","Reiniciar a análise visual usando a transcrição anterior? Requer checkpoint válido de fala."):return
            extra=["--reuse-speech","--rescan-visual"]
        selected.set(next(k for k,v in c["tools"].items() if v=="vision_common.media_recovery"))
        launch(explicit_args=[source,"--prior",prior,"--out",str(out),"--project",c["project"],"--consent",*extra],output=out)
    if "vision_common.media_recovery" in c["tools"].values():
        ttk.Button(buttons,text="Recuperar transcrição",command=recover_dialog).pack(side=button_side,padx=4,pady=3,fill="x")
    if "vision_common.transcript_editor" in c["tools"].values():
        def open_editor():
            if state["proc"] is not None:return
            selected.set(next(k for k,v in c["tools"].items() if v=="vision_common.transcript_editor"))
            launch(explicit_args=["--project",c["project"]])
        ttk.Button(buttons,text="Editor de fala",command=open_editor).pack(side=button_side,padx=4,pady=3,fill="x")
    def api_dialog():
        from .perception_panel import open_panel
        if state.get("api_window") is not None and state["api_window"].winfo_exists():
            state["api_window"].lift();return
        state["api_window"]=open_panel(root,c["project"])
    api_button=ttk.Button(buttons,text="API local / Integrações",command=api_dialog)
    api_button.pack(side=button_side,padx=4,pady=3,fill="x")
    ttk.Button(buttons,text="Abrir resultados",command=open_output).pack(side=button_side,padx=4,pady=3,fill="x")
    def cancel():
        if state["proc"] is not None:state["proc"].terminate()
    ttk.Button(buttons,text="Interromper",command=cancel).pack(side=button_side,fill="x",pady=3)
    def close():
        if state["proc"] is not None:
            messagebox.showinfo("Execução ativa","Interrompa ou aguarde a ferramenta antes de fechar.");return
        root.destroy()
    root.protocol("WM_DELETE_WINDOW",close)
    if theme["layout"]!="bench":
        ttk.Separator(controls).pack(fill="x",pady=12)
        ttk.Label(controls,text="PROCESSAMENTO PRIVADO",foreground=accent,font=("TkDefaultFont",9,"bold")).pack(anchor="w")
        ttk.Label(controls,text="Mídia permanece no computador.\nModelos sob autorização.",foreground=muted,justify="left").pack(anchor="w",pady=6)
    if a.smoke_media:
        import time
        try:
            with tempfile.TemporaryDirectory(prefix="vision-gui-test-") as tmp:
                p=Path(tmp)/"foto.png";Image.new("RGB",(120,80),"white").save(p)
                root.update_idletasks();root.update();screenshot(root,"01-painel");media_dialog(test_file=p,test_dest=tmp)
                deadline=time.monotonic()+120
                while state["proc"] is not None and time.monotonic()<deadline:
                    root.update();time.sleep(.05)
                assert state["proc"] is None,"Mining did not finish"
                refresh_progress();root.update_idletasks()
                assert progress_value.get()==100 and state["preview_image"] is not None, f"Progress={progress_value.get()}, preview={state['preview_path']}, status={status.get()}, log={log.get('1.0','end')}"
                assert (Path(state["output"])/"000001"/"aula.docx").is_file()
                screenshot(root,"03-resultados");print("GUI media selection, processing, preview and DOCX: PASS",flush=True)
        finally:root.destroy()
    elif a.smoke_gui:
        try:
            root.update_idletasks();root.update();assert combo.winfo_ismapped()
            if "vision_common.media_mining" in c["tools"].values():
                assert media_button.winfo_ismapped()
                win=media_dialog();root.update_idletasks();root.update();assert win.winfo_ismapped()
                win.destroy()
            from .perception_panel import open_panel
            assert api_button.winfo_ismapped()
            api=open_panel(root,c["project"],test_port=0);root.update_idletasks();root.update()
            assert api.winfo_ismapped()
            screenshot(api,"04-api-local");api.destroy()
            print("GUI criada, mineração e API local testadas:",c["project"],flush=True)
        finally:root.destroy()
    else:root.mainloop()
if __name__=="__main__":main()
