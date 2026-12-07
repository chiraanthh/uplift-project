import sys, glob
from PIL import Image, ImageDraw
R=sys.argv[1]; per=int(sys.argv[2]) if len(sys.argv)>2 else 8
files=sorted(glob.glob(f"{R}/render/p*.png"))
w,h=Image.open(files[0]).size
cols=4
for s in range(0,len(files),per):
    chunk=files[s:s+per]; rows=(len(chunk)+cols-1)//cols
    sheet=Image.new("RGB",(cols*(w+10)+10, rows*(h+30)+10),"#888")
    d=ImageDraw.Draw(sheet)
    for i,f in enumerate(chunk):
        x=10+(i%cols)*(w+10); y=10+(i//cols)*(h+30)
        sheet.paste(Image.open(f),(x,y+20)); d.text((x,y+2),f.split('/')[-1],fill="white")
    sheet.save(f"{R}/render/sheet_{s//per+1}.png"); print(f"{R}/render/sheet_{s//per+1}.png", sheet.size)
