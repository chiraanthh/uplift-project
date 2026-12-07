import fitz, json, sys, re
R=sys.argv[1]
doc=fitz.open(f"{R}/render/report.pdf")
print("pages", doc.page_count)
secs=["Abstract","Introduction and Problem Statement","Objectives and Scope","Literature Survey","System / Block Diagram and Description","Methodology","Datasets and Experimental Design","Software Flowchart, Tools and Output Screens","Data and API Architecture","Algorithms and Models Used","Quantitative Outputs of the Developed Product","Results and Discussion","ML System - 10 Design Steps","Advantages, Limitations and Future Enhancements","Conclusion","Visuals","References"]
found={}
toc_end=None
for i,p in enumerate(doc):
    t=p.get_text()
    if "Table of Contents" in t: toc_end=i
for i,p in enumerate(doc):
    if toc_end is not None and i<=toc_end: continue
    # heading lines: big bold navy text
    for b in p.get_text("dict")["blocks"]:
        for l in b.get("lines",[]):
            s="".join(sp["text"] for sp in l["spans"]).strip()
            size=max(sp["size"] for sp in l["spans"]) if l["spans"] else 0
            if s in secs and size>=14 and s not in found: found[s]=i+1
print(json.dumps(found,indent=0)); missing=[s for s in secs if s not in found]; print("missing",missing)
json.dump(found,open(f"{R}/toc_pages.json","w"),indent=1)
for i,p in enumerate(doc):
    p.get_pixmap(dpi=int(sys.argv[2]) if len(sys.argv)>2 else 50).save(f"{R}/render/p{i+1:02d}.png")
