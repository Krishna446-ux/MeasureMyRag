from pydantic import BaseModel
from ingest import File, load_docs  # FIX: Imported load_docs for the test block at the bottom
import re
from config import INGESTION_PATH, SIMPLE_CHUNK_SIZE,SIMPLE_OVERLAP,MD_MAX_CHARS,MD_OVERLAP,MD_MIN_CHARS


class Chunk(BaseModel):
    doc_id: str
    chunk_id: str
    content: str
    source: str
    section: str
    title: str
    has_code: bool
    chunk_index: int
    strategy: str


def chunk_simple(files: list[File], chunk_size: int = SIMPLE_CHUNK_SIZE, overlap: int = SIMPLE_OVERLAP) -> list[Chunk]:
    """
    Blindly slices the raw text every N characters, based on chunksize, regardless of senteneces,paragraph, markdown structure
    BaseLine strategy, Every strat we use later is supposed to be better then this
    """
    strategy = "simple"
    chunks = []
    for file in files:
        file_text = file.content
        step = chunk_size - overlap
        # breaking text with overlap
        for idx, pos in enumerate(range(0, len(file_text), step)):
            chunk_content = file_text[pos : pos + chunk_size].strip()
            if len(chunk_content) < 40:  # FIX: Skip tiny leftover fragments under 40 chars
                continue
            # FIX: Prepend parent context header so simple vs markdown benchmark stays fair
            content = f"Document: {file.title} | Section: {file.section}\n\n{chunk_content}"
            # we formed the chunk id using doc_id since each chunk is specific to a doc, we combined it with strategy used and idx of the chunk. since its chunk is unique for a doc, it can be given idx specific to it
            chunk_id = f"{file.doc_id}_{strategy}_{idx}"
            has_code = "```" in content
            chunk = Chunk(
                doc_id=file.doc_id,
                chunk_id=chunk_id,
                content=content,
                source=file.source,
                section=file.section,
                title=file.title,
                has_code=has_code,
                chunk_index=idx,
                strategy=strategy,
            )
            chunks.append(chunk)
    return chunks


def chunk_markdown(files: list[File], max_chars: int = MD_MAX_CHARS, overlap: int = MD_OVERLAP,min_chars:int=MD_MIN_CHARS) -> list[Chunk]:
    """
    We are doing document aware splitting here. basically
    we lookout for ##(Heading 2) and ###(Heading 3) and split based on that knowledge, hence document aware

    If in case single heading is too big, it splits based on \n\n for it. (document aware once again) So as to never cut midsentece

    Parent context injection, Prepends Document: {file.title} | Section: {file.section} to every chunk so even the 6th subsection of advanced-dependencies.md still carries the parent topic name into the embedding vector.
    """
    chunks = []
    for file in files:
        file_content = file.content
        """
        (?=..........) is a positive lookahead
        checks if a specific pattern comes right after your current position, without actually consuming or including that pattern in the match.
        standing at a doorway and peeking into the next room. You confirm what is inside, and based on that, you decide whether to act—without actually stepping into the room or taking anything from it. otherwise regex simply deletes whatever matches it
        Example Below
        Title text
        ## Setup
        Install Python.
        ### Step 1
        Run the script.

        Results after splitting

        [
            "Title text",
            "\n## Setup\nInstall Python.",
            "\n### Step 1\nRun the script."
        ]
        """
        sections = re.split(r"(?=\n#{2,3}\s+)", file_content)
        chunk_idx = 0
        strategy = "markdown"
        for section_text in sections:
            clean_sec = section_text.strip()  # removes white spaces from starting and ending
            if len(clean_sec) < min_chars:
                continue  # Jump to next

            elif len(clean_sec) <= max_chars:
                content = f"Document: {file.title} | Section: {file.section}\n\n{clean_sec}"
                chunk_id = f"{file.doc_id}_{strategy}_{chunk_idx}"
                has_code = "```" in content
                chunk = Chunk(
                    doc_id=file.doc_id,
                    chunk_id=chunk_id,
                    content=content,
                    source=file.source,
                    section=file.section,
                    title=file.title,
                    has_code=has_code,
                    chunk_index=chunk_idx,
                    strategy=strategy,
                )
                chunks.append(chunk)
                chunk_idx += 1
            else:
                clean_sections = clean_sec.split("\n\n")
                current = ""
                for text in clean_sections:
                    # FIX: Check if adding `text` fits inside max_chars BEFORE appending (prevents mid-paragraph slice)
                    if len(current) + len(text) + 2 <= max_chars:
                        current = f"{current}\n\n{text}".strip()
                    else:
                        if len(current) >= min_chars:  # FIX: Emit accumulated paragraphs only if non-empty/valid length
                            content = f"Document: {file.title} | Section: {file.section}\n\n{current}"
                            chunk_id = f"{file.doc_id}_{strategy}_{chunk_idx}"
                            has_code = "```" in content
                            chunk = Chunk(
                                doc_id=file.doc_id,
                                chunk_id=chunk_id,
                                content=content,
                                source=file.source,
                                section=file.section,
                                title=file.title,
                                has_code=has_code,
                                chunk_index=chunk_idx,
                                strategy=strategy,
                            )
                            chunk_idx += 1
                            chunks.append(chunk)
                        # FIX: Carry tail overlap from previous chunk and start new buffer with current paragraph `text`
                        tail = current[-overlap:] if len(current) > overlap else current
                        current = f"{tail}\n\n{text}".strip()
                        # Guard: if a single paragraph itself exceeds max_chars, slice it with a sliding window
                        if len(current) > max_chars:
                            step = max_chars - overlap
                            for pos in range(0, len(current), step):
                                piece = current[pos : pos + max_chars].strip()
                                if len(piece) >= min_chars:
                                    content = f"Document: {file.title} | Section: {file.section}\n\n{piece}"
                                    chunk_id = f"{file.doc_id}_{strategy}_{chunk_idx}"
                                    chunks.append(
                                        Chunk(
                                            doc_id=file.doc_id,
                                            chunk_id=chunk_id,
                                            content=content,
                                            source=file.source,
                                            section=file.section,
                                            title=file.title,
                                            has_code="```" in content,
                                            chunk_index=chunk_idx,
                                            strategy=strategy,
                                        )
                                    )
                                    chunk_idx += 1
                            current = ""  # Reset buffer since we already emitted all pieces

                #LEFTOVER
                
                if len(current) >= min_chars:  # FIX: Skip tiny leftover fragments under 40 chars
                    content = f"Document: {file.title} | Section: {file.section}\n\n{current}"
                    # create new chunk
                    chunk_id = f"{file.doc_id}_{strategy}_{chunk_idx}"
                    has_code = "```" in content
                    chunk = Chunk(
                        doc_id=file.doc_id,
                        chunk_id=chunk_id,
                        content=content,
                        source=file.source,
                        section=file.section,
                        title=file.title,
                        has_code=has_code,
                        chunk_index=chunk_idx,
                        strategy=strategy,
                    )
                    chunk_idx += 1
                    chunks.append(chunk)

    return chunks


# FIX: Added quick verification runner
if __name__ == "__main__":
    files = load_docs(INGESTION_PATH)
    simple_chunks = chunk_simple(files)
    md_chunks = chunk_markdown(files)
    print("Simple chunks:", len(simple_chunks))
    print("Markdown chunks:", len(md_chunks))
    if md_chunks:
        print("Sample MD chunk metadata:", md_chunks[0].model_dump(exclude={"content"}))
        print("Sample MD chunk content:\n", md_chunks[0].content[:300])
        
CHUNKERS={
    "markdown":chunk_markdown,
    "simple":chunk_simple,
}