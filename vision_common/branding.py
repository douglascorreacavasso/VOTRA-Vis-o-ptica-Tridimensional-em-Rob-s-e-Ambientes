"""Visual identities shared as a contract, not as a single visual layout."""
PROFILES={
 "OTA":dict(title="OTA  /  Observation Studio",tag="INTELIGÊNCIA VISUAL",desc="Observe, compare e interprete evidências.",bg="#081523",panel="#10253B",card="#17334C",fg="#EAF7FF",muted="#9DBAD1",accent="#48D9F5",second="#448BFF",layout="sidebar",doc="007A9C"),
 "OCROTA":dict(title="OCROTA  /  Optical Lab",tag="LABORATÓRIO ÓPTICO",desc="Contornos, superfícies e precisão espacial.",bg="#101D18",panel="#1A3026",card="#254237",fg="#F1FAF4",muted="#A5C8B1",accent="#A9F36F",second="#F5D28B",layout="bench",doc="347A45"),
 "VOTRA":dict(title="VOTRA  /  Spatial Command",tag="PERCEPÇÃO ESPACIAL",desc="Rastreie mudanças, trajetórias e ambientes.",bg="#160F24",panel="#271C3B",card="#382952",fg="#F7F0FF",muted="#C6B3DD",accent="#C9A2FF",second="#F7BF72",layout="command",doc="7250A6"),
 "Vision":dict(title="Vision  /  Aula ilustrada",tag="MINERAÇÃO MULTIMÍDIA",desc="Evidências e transcrição.",bg="#101B2B",panel="#1B2C40",card="#243951",fg="#EDF5FF",muted="#AABBD0",accent="#56DBFF",second="#448BFF",layout="sidebar",doc="007A9C")
}

def profile(project):
    return PROFILES.get(project,PROFILES["Vision"])

def icon(project,size=256):
    from PIL import Image,ImageDraw
    p=profile(project);im=Image.new("RGBA",(256,256),(0,0,0,0));d=ImageDraw.Draw(im)
    d.rounded_rectangle((8,8,248,248),radius=46,fill=p["panel"],outline=p["accent"],width=7)
    a=p["accent"];s=p["second"]
    if project=="OTA":
        d.ellipse((46,75,210,181),outline=a,width=9);d.ellipse((97,97,159,159),fill=s)
        d.line((30,128,226,128),fill=a,width=3)
        for x,y in ((40,49),(216,49),(40,207),(216,207)):d.ellipse((x-6,y-6,x+6,y+6),fill=a)
    elif project=="OCROTA":
        for off in (0,17,34):
            d.polygon([(128,42+off),(211-off,89+off//2),(211-off,168-off//2),(128,215-off),(45+off,168-off//2),(45+off,89+off//2)],outline=a if off!=17 else s,width=6)
        d.line((128,76,128,181),fill=s,width=5)
    else:
        pts=[(128,45),(50,96),(206,96),(50,177),(206,177),(128,216),(128,130)]
        for i,j in ((0,1),(0,2),(1,3),(2,4),(3,5),(4,5),(0,6),(1,6),(2,6),(3,6),(4,6),(5,6)):d.line((pts[i],pts[j]),fill=a,width=5)
        for x,y in pts:d.ellipse((x-9,y-9,x+9,y+9),fill=s)
    return im.resize((size,size))

def install_icon(project,path):
    icon(project).save(path,format="ICO",sizes=[(16,16),(32,32),(48,48),(64,64),(128,128),(256,256)])
