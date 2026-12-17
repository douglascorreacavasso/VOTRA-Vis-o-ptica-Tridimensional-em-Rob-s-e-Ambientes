"""Local graphical transcript review. Original evidence is never overwritten."""
import argparse,json,os,tempfile,wave,math,threading,queue,re,unicodedata
from pathlib import Path
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
from .branding import profile
from .transcript_review import template,apply,read_json
from .media_mining import digest,write_json,extract_audio,stamp

def export_audio_segment(source,source_hash,row,target):
    source=Path(source);target=Path(target)
    if target.exists():raise FileExistsError(target)
    if digest(source)!=source_hash:raise ValueError("Vídeo diferente da origem registrada.")
    a,b=row["start_s"],row["end_s"]
    if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in (a,b)) or a<0 or b<=a or b-a>600:raise ValueError("Intervalo inválido ou superior a 10 minutos.")
    with tempfile.TemporaryDirectory() as d:
        wav=Path(d)/"audio.wav";info=extract_audio(source,wav)
        if not info:raise ValueError("Vídeo sem áudio.")
        with wave.open(str(wav),"rb") as f:
            rate=f.getframerate();first=round(a*rate);last=min(f.getnframes(),round(b*rate))
            if first>=last:raise ValueError("Trecho fora do áudio.")
            f.setpos(first);data=f.readframes(last-first);params=f.getparams()
        if digest(source)!=source_hash:raise ValueError("Origem alterada durante a leitura.")
        with target.open("xb") as raw:
            with wave.open(raw,"wb") as out:out.setparams(params);out.writeframes(data)

# Curated seed glossary. Suggestions are never applied automatically.
GLOSSARY=("Redis","PostgreSQL","JavaScript","TypeScript","Python","Docker","Kubernetes","GitHub","OpenCV","PyTorch","NumPy","WebSocket","HTTP","HTTPS","JSON","SQL","API","REST","FFmpeg","Whisper","PortAudio","estereoscopia","fotogrametria","triangulação","calibração","diarização","segmentação","infográfico","mimetismo","oclusão","paralaxe","quaternion","texturização","renderização","malha","normalização","interpolação")

def normalize_term(value):
    return "".join(c for c in unicodedata.normalize("NFKD",value.casefold()) if not unicodedata.combining(c))

def load_glossary(path):
    with Path(path).open("rb") as f:
        raw=f.read(131073)
    if len(raw)>131072:raise ValueError("Glossário excede 128 KiB.")
    terms=[]
    for line in raw.decode("utf-8-sig").splitlines():
        line=line.strip()
        if not line or line.startswith("#"):continue
        if len(line)>100 or not line.isprintable():raise ValueError("Termo inválido.")
        terms.append(line)
        if len(terms)>1000:raise ValueError("Máximo de 1000 termos.")
    return tuple(dict.fromkeys(terms))

def glossary_suggestions(text,terms=GLOSSARY):
    from difflib import SequenceMatcher
    words=list(dict.fromkeys(re.findall(r"[^\W_]+",text[:2000],flags=re.UNICODE)))[:40]
    out=[]
    for word in words:
        key=normalize_term(word)
        if len(key)<4 or word in terms:continue
        ranked=[]
        for term in terms:
            target=normalize_term(term)
            if abs(len(target)-len(key))>3 or " " in target:continue
            score=SequenceMatcher(None,key,target).ratio()
            if score>=.74:ranked.append((score,term))
        if ranked:
            out.append((word,max(ranked,key=lambda x:(x[0],x[1]))[1]))
    return out[:12]

def audio_backend():
    import sounddevice as sd
    return sd

def play_wav(path,cancel,backend=None):
    """Play bounded PCM chunks using one stream; abort on cancellation."""
    if cancel.is_set():return False
    backend=audio_backend() if backend is None else backend
    with wave.open(str(path),"rb") as wav:
        if wav.getsampwidth()!=2:raise ValueError("PCM de 16 bits necessário.")
        stream=backend.RawOutputStream(samplerate=wav.getframerate(),channels=wav.getnchannels(),dtype="int16")
        try:
            stream.start()
            while not cancel.is_set():
                chunk=wav.readframes(max(1,wav.getframerate()//20))
                if not chunk:break
                stream.write(chunk)
            if cancel.is_set():stream.abort();return False
            stream.stop();return True
        except BaseException:
            stream.abort();raise
        finally:stream.close()


class Editor:
    def __init__(self,root,project):
        self.root=root;self.project=project;self.theme=profile(project);self.data=None;self.prior=None;self.source=None;self.current=None;self.visible=[]
        self.play_thread=None;self.cancel_audio=threading.Event();self.audio_results=queue.Queue();self.glossary=GLOSSARY
        root.title(project+" — Revisão de transcrição");root.geometry("1040x670");root.minsize(780,530);root.configure(bg=self.theme["bg"])
        bar=ttk.Frame(root,padding=10);bar.pack(fill="x")
        ttk.Button(bar,text="Abrir análise",command=self.open_analysis).pack(side="left",padx=3)
        ttk.Button(bar,text="Abrir rascunho",command=self.open_draft).pack(side="left",padx=3)
        ttk.Button(bar,text="Salvar rascunho",command=self.save_draft).pack(side="left",padx=3)
        ttk.Button(bar,text="Gerar documento revisado",command=self.generate).pack(side="right",padx=3)
        tk.Label(root,text=self.theme["title"]+"  |  REVISÃO DE FALA",bg=self.theme["bg"],fg=self.theme["accent"],font=("TkDefaultFont",15,"bold")).pack(anchor="w",padx=15,pady=(6,4))
        self.info=tk.StringVar(value="Abra a pasta de uma aula processada. As correções geram uma nova pasta.")
        ttk.Label(root,textvariable=self.info,wraplength=940).pack(fill="x",padx=15,pady=5)
        pane=ttk.Panedwindow(root,orient="horizontal");pane.pack(fill="both",expand=True,padx=12,pady=8)
        left=ttk.Frame(pane,padding=7);right=ttk.Frame(pane,padding=7);pane.add(left,weight=1);pane.add(right,weight=2)
        self.query=tk.StringVar();self.flagged=tk.BooleanVar()
        ttk.Label(left,text="Buscar no texto").pack(anchor="w")
        ttk.Entry(left,textvariable=self.query).pack(fill="x");self.query.trace_add("write",lambda *_:self.refresh())
        ttk.Checkbutton(left,text="Somente intervalos sinalizados",variable=self.flagged,command=self.refresh).pack(anchor="w",pady=5)
        lf=ttk.Frame(left);lf.pack(fill="both",expand=True)
        self.list=tk.Listbox(lf,exportselection=False,bg=self.theme["panel"],fg=self.theme["fg"],selectbackground=self.theme["doc"].join(["#",""]),font=("TkDefaultFont",10))
        scroll=ttk.Scrollbar(lf,orient="vertical",command=self.list.yview);self.list.configure(yscrollcommand=scroll.set);scroll.pack(side="right",fill="y");self.list.pack(side="left",fill="both",expand=True)
        self.list.bind("<<ListboxSelect>>",self.select)
        self.time=tk.StringVar(value="Selecione um segmento")
        ttk.Label(right,textvariable=self.time).pack(anchor="w",pady=(0,6))
        ttk.Label(right,text="Texto reconhecido (preservado)").pack(anchor="w")
        self.original=tk.Text(right,height=6,wrap="word",state="disabled",bg=self.theme["panel"],fg=self.theme["fg"]);self.original.pack(fill="both",expand=True,pady=(3,8))
        ttk.Label(right,text="Correção manual — ou mantenha o original").pack(anchor="w")
        self.corrected=tk.Text(right,height=8,wrap="word",bg=self.theme["card"],fg=self.theme["fg"],insertbackground=self.theme["fg"]);self.corrected.pack(fill="both",expand=True,pady=3)
        actions=ttk.Frame(right);actions.pack(fill="x",pady=6)
        ttk.Button(actions,text="Restaurar original",command=self.restore).pack(side="left")
        ttk.Button(actions,text="Exportar trecho WAV",command=self.audio).pack(side="right")
        playback=ttk.Frame(right);playback.pack(fill="x",pady=4)
        self.play_button=ttk.Button(playback,text="Ouvir trecho",command=self.play);self.play_button.pack(side="left",padx=2)
        ttk.Button(playback,text="Parar",command=self.stop_audio).pack(side="left",padx=2)
        ttk.Button(playback,text="Glossário",command=self.show_glossary).pack(side="left",padx=2)
        ttk.Button(playback,text="Importar termos",command=self.import_glossary).pack(side="left",padx=2)
        ttk.Label(root,text="Os intervalos sinalizados permanecem pendentes. Confira a fala no áudio original antes de corrigir.",wraplength=950).pack(fill="x",padx=15,pady=(0,10))
        root.protocol("WM_DELETE_WINDOW",self.close)
    def load(self,prior,source):
        prior=Path(prior);source=Path(source)
        with tempfile.TemporaryDirectory() as d:data=template(prior,Path(d)/"review.json")
        if digest(source)!=data["source_sha256"]:raise ValueError("Vídeo não corresponde ao checkpoint.")
        self.stop_audio()
        self.data=data;self.prior=prior;self.source=source;self.current=None;self.visible=[]
        self.corrected.delete("1.0","end");self.query.set("");self.flagged.set(False);self.refresh()
        self.info.set(f"{source.name}  |  {len(data['rows'])} segmentos  |  {len(data['review_intervals'])} intervalos sinalizados")
    def open_analysis(self):
        prior=filedialog.askdirectory(parent=self.root,title="Pasta com speech-checkpoint.json")
        if not prior:return
        source=filedialog.askopenfilename(parent=self.root,title="Vídeo original")
        if not source:return
        if self.data and not messagebox.askyesno("Nova análise","Descartar o rascunho aberto? Salve antes se necessário.",parent=self.root):return
        try:self.load(prior,source)
        except Exception as e:messagebox.showerror("Não foi possível abrir",str(e),parent=self.root)
    def persist(self):
        if self.data is None or self.current is None:return
        r=self.data["rows"][self.current];value=self.corrected.get("1.0","end-1c")
        r["corrected_text"]=value if value.strip() and value!=r["original_text"] else None
    def is_flagged(self,r):
        return any(r["start_s"]<x["end_s"] and r["end_s"]>x["start_s"] for x in self.data["review_intervals"])
    def refresh(self):
        if not self.data:return
        self.stop_audio();self.persist();old=self.current;self.current=None;self.list.delete(0,"end");self.visible=[]
        query=self.query.get().casefold()
        for r in self.data["rows"]:
            if self.flagged.get() and not self.is_flagged(r):continue
            if query not in (r["original_text"]+" "+(r["corrected_text"] or "")).casefold():continue
            self.visible.append(r["index"])
            mark="! " if self.is_flagged(r) else "  ";edited=" *" if r["corrected_text"] else ""
            self.list.insert("end",mark+stamp(r["start_s"])+"  "+r["original_text"].strip()[:44]+edited)
        if self.visible:
            pos=self.visible.index(old) if old in self.visible else 0
            self.list.selection_set(pos);self.list.see(pos);self.select()
        else:self.time.set("Nenhum segmento encontrado");self.corrected.delete("1.0","end");self.show_original("")
    def show_original(self,text):
        self.original.configure(state="normal");self.original.delete("1.0","end");self.original.insert("1.0",text);self.original.configure(state="disabled")
    def select(self,event=None):
        choice=self.list.curselection()
        if not choice or not self.data:return
        if self.current != self.visible[choice[0]]:self.stop_audio()
        self.persist();self.current=self.visible[choice[0]];r=self.data["rows"][self.current]
        self.time.set(stamp(r["start_s"])+" — "+stamp(r["end_s"])+("  |  REVISAR ÁUDIO" if self.is_flagged(r) else ""))
        self.show_original(r["original_text"]);self.corrected.delete("1.0","end");self.corrected.insert("1.0",r["corrected_text"] or r["original_text"])
    def restore(self):
        if self.current is not None:
            r=self.data["rows"][self.current];self.corrected.delete("1.0","end");self.corrected.insert("1.0",r["original_text"]);self.persist()
    def save_draft(self):
        if not self.data:return
        self.persist();p=filedialog.asksaveasfilename(parent=self.root,defaultextension=".json",filetypes=[("Rascunho JSON","*.json")])
        if p:
            try:
                # Never overwrite input checkpoints or a previous draft.
                if Path(p).exists():raise FileExistsError("Escolha um novo nome para o rascunho.")
                write_json(Path(p),self.data);self.info.set("Rascunho salvo: "+p)
            except Exception as e:messagebox.showerror("Rascunho",str(e),parent=self.root)
    def open_draft(self):
        if not self.data:messagebox.showinfo("Rascunho","Abra a análise original antes de abrir o rascunho.",parent=self.root);return
        p=filedialog.askopenfilename(parent=self.root,filetypes=[("Rascunho JSON","*.json")])
        if not p:return
        try:
            draft=read_json(p)
            if any(draft[k]!=self.data[k] for k in ("schema","source_sha256","checkpoint_sha256")) or len(draft["rows"])!=len(self.data["rows"]):raise ValueError("Rascunho de outra análise.")
            for old,new in zip(self.data["rows"],draft["rows"]):
                if any(old[k]!=new[k] for k in ("index","start_s","end_s","original_text")):raise ValueError("Segmentos originais alterados.")
                v=new.get("corrected_text")
                if v is not None and (not isinstance(v,str) or len(v)>20000):raise ValueError("Correção inválida.")
            for old,new in zip(self.data["rows"],draft["rows"]):old["corrected_text"]=new.get("corrected_text")
            self.current=None;self.refresh()
        except Exception as e:messagebox.showerror("Rascunho",str(e),parent=self.root)
    def generate_to(self,out):
        if not self.data:raise ValueError("Abra uma análise.")
        self.persist()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"review.json";write_json(p,self.data)
            return apply(self.source,self.prior,p,out,self.project)
    def generate(self):
        if not self.data:return
        base=filedialog.askdirectory(parent=self.root,title="Pasta de destino")
        if not base:return
        from datetime import datetime
        out=Path(base)/("Revisao-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
        try:
            self.root.configure(cursor="watch");self.root.update_idletasks();self.generate_to(out);self.info.set("Documento e legendas gerados: "+str(out))
        except Exception as e:messagebox.showerror("Revisão",str(e),parent=self.root)
        finally:self.root.configure(cursor="")
    def audio(self):
        if self.current is None:return
        p=filedialog.asksaveasfilename(parent=self.root,defaultextension=".wav",filetypes=[("Áudio WAV","*.wav")])
        if p:
            try:self.root.configure(cursor="watch");self.root.update_idletasks();export_audio_segment(self.source,self.data["source_sha256"],self.data["rows"][self.current],p);self.info.set("Trecho original exportado: "+p)
            except Exception as e:messagebox.showerror("Áudio",str(e),parent=self.root)
            finally:self.root.configure(cursor="")
    def play(self):
        if self.current is None:return
        if self.play_thread is not None and self.play_thread.is_alive():
            self.info.set("Aguarde o encerramento da reprodução anterior.");return
        self.cancel_audio=threading.Event()
        cancel=self.cancel_audio;source=self.source;sha=self.data["source_sha256"]
        row=dict(self.data["rows"][self.current]);results=self.audio_results
        self.info.set("Preparando áudio original...")
        self.play_button.configure(state="disabled")
        def work():
            try:
                with tempfile.TemporaryDirectory() as d:
                    path=Path(d)/"review.wav"
                    if not cancel.is_set():export_audio_segment(source,sha,row,path)
                    if cancel.is_set():return
                    results.put((cancel,"Reproduzindo trecho original..."))
                    ok=play_wav(path,cancel)
                    results.put((cancel,"Reprodução concluída." if ok else "Reprodução interrompida."))
            except Exception as exc:
                results.put((cancel,"Áudio indisponível: "+str(exc)+" | Use Exportar WAV."))
        self.play_thread=threading.Thread(target=work,daemon=True)
        self.play_thread.start();self.root.after(50,self.poll_audio)
    def poll_audio(self):
        while True:
            try:token,message=self.audio_results.get_nowait()
            except queue.Empty:break
            if token is self.cancel_audio and not token.is_set():self.info.set(message)
        if self.play_thread is not None and self.play_thread.is_alive():
            self.root.after(50,self.poll_audio)
        else:
            self.play_thread=None;self.play_button.configure(state="normal")
            if self.cancel_audio.is_set():self.info.set("Reprodução interrompida.")
    def stop_audio(self):
        if self.play_thread is not None and self.play_thread.is_alive():
            self.cancel_audio.set();self.info.set("Interrompendo áudio...")
    def import_glossary(self):
        path=filedialog.askopenfilename(parent=self.root,filetypes=[("Glossário UTF-8","*.txt")])
        if path:
            try:
                self.glossary=tuple(dict.fromkeys((*GLOSSARY,*load_glossary(path))))
                self.info.set(f"Glossário carregado: {len(self.glossary)} termos (sessão atual).")
            except Exception as exc:messagebox.showerror("Glossário",str(exc),parent=self.root)
    def show_glossary(self):
        if self.current is None:return
        text=self.corrected.get("1.0","end-1c")
        suggestions=glossary_suggestions(text,self.glossary)
        content="\n".join(f"{word} → {term}" for word,term in suggestions) or "Sem sugestões próximas."
        messagebox.showinfo("Glossário técnico — revisão manual",content+"\n\nConfira o áudio antes de corrigir. Nenhuma troca automática.",parent=self.root)
    def close(self):
        if not self.data or messagebox.askyesno("Fechar","Fechar o editor? Salve o rascunho antes de sair.",parent=self.root):
            self.stop_audio();self.root.destroy()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--project",choices=["OTA","OCROTA","VOTRA","Vision"],default=os.environ.get("VISION_PROJECT","Vision"));p.add_argument("--check-audio-backend",action="store_true");a=p.parse_args()
    if a.check_audio_backend:print(audio_backend().get_portaudio_version());return
    root=tk.Tk();Editor(root,a.project);root.mainloop()
if __name__=="__main__":main()
