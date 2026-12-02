from pydantic import BaseModel
from pathlib import Path
import hashlib 
import re
class File(BaseModel):
    doc_id:str
    content:str
    source:str
    section:str
    title:str
    content_hash:str
    has_code:bool
    
# Converting back to a standard Python dictionary (useful later for Vector DBs):

# meta_dict = my_book.metadata.model_dump()

default_path="/Users/krishnasinghparmar/Desktop/Project/MeasureMyRag/data/fastapi-master"

def load_docs(path:str)->list[File]:
    '''
    Input the address of where to look for files
    Outputs 
    for each .md file gives a dictionary containing the doc_id
    content and metadata about it
    '''
    base_folder = Path(path)
    docs_folder = base_folder / "docs/en/docs"  # FIX 1: Target only English docs, skip translations
    files=[]
    
    for file_path in docs_folder.rglob("*.md"):
        
        #encoding is basically a rulebook, for assigning characters to a number
        # content 
        
        content=file_path.read_text(encoding="utf-8")
        #source 
        # get the relative path from the base folder (normalized with forward slashes) like for mac and windows, slashes are different direction
        
        rel_path=file_path.relative_to(base_folder).as_posix()
        #section name
        parts=Path(rel_path).parts
        section=parts[0] if len(parts)>4 else "root"
        
        #title
        
        #doc_id
        # Encode string to bytes -> hash with SHA256 -> get hex string -> slice first 16 chars
        doc_id=hashlib.sha256(rel_path.encode("utf-8")).hexdigest()[:16]
        
        #search finds the first place the pattern matches, reMUTLINE is so that each line is covered
        #^ and $ matches the start and end of the line, by default only the first line
        #+ means 1 or more times 
        # \s is space \t tab \n newline
        #() is caputre group, bascially when matched, also take it out 
        
        
        
        #cleaning 
        
        # sub stands for substitute. so remove first part with the second
        
        # {3,} means more then 3 times so its looking 3 or more newline and replacing them with, you guessed it, Two new lines
        
        # remove YAML FrontMatter
        
        '''
        YAML frontmatter is a block of key-value metadata placed at the very top of a file—usually a Markdown document—enclosed between two lines of three dashes (---). It stores structured information about a file (such as titles, dates, tags, or routing rules) that tools can read without displaying the raw metadata in the rendered content
        '''
        #re.DOTALL for . to match newline too
        cleaned=re.sub(r"^---\n*.*?\n*---","",content,flags=re.DOTALL)
        
        # header anchor slugs
        # attached to #headings
        # ### Partial updates recap { #partial-updates-recap }
        cleaned=re.sub(r"\s*\{\s*#.*?\}","",cleaned)
        
        
        #External code includes 
        #{* ../../docs_src/body_updates/tutorial002.py hl[32] *}
        
        cleaned=re.sub(r"\{\*.*?\*\}","",cleaned)
        
        #HTML Comments 
        
        cleaned=re.sub(r"<!--.*?-->","",cleaned,flags=re.DOTALL)
        
        
        
        
        
        cleaned=re.sub(r"\n{3,}","\n\n",cleaned)
        
        
        #title
        match=re.search(r"^#\s+(.+)$",cleaned,flags=re.MULTILINE)
        #group 0 pulls the entire thing, # Chapter One
        #group 1 pulls the Chapter One
        title =match.group(1) if match else "UNKNOWN"
        
        #content hash
        content_hash=hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:16]
        
        # for code blocks , in .md they are stored inside "```"
        has_code = "```" in cleaned
        
        '''
        class File(BaseModel):
            doc_id:str
            content:str
            source:str
            section:str
            title:str
            content_hash:str
            has_code:bool
        '''
        
        f=File(doc_id=doc_id,content=cleaned,title=title,source=rel_path,section=section,content_hash=content_hash,has_code=has_code)
        
        files.append(f)
        
    return files
        
        
    

if __name__=="__main__":
    files=load_docs(default_path)
    print("Number of files found: ",len(files))
    if files:
        print("Sample metadata:", files[0].model_dump(exclude={"content"}))