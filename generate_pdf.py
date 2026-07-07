"""Convert report_submission.md to Group48.pdf with embedded images using pymupdf."""
import pymupdf  # fitz
from pathlib import Path
import re
import markdown

BASE_DIR = Path(__file__).parent
MD_FILE = BASE_DIR / "report_submission.md"
OUTPUT_PDF = BASE_DIR / "Group48.pdf"
ASSETS_DIR = BASE_DIR / "assets"

# Read markdown
md_text = MD_FILE.read_text(encoding="utf-8")

# Convert relative image paths to absolute file paths for the HTML renderer
def fix_image_paths(text):
    def replacer(match):
        alt = match.group(1)
        src = match.group(2)
        abs_path = (BASE_DIR / src).resolve()
        return f'![{alt}](file:///{abs_path.as_posix()})'
    return re.sub(r'!\[([^\]]*)\]\(([^)]+)\)', replacer, text)

md_text = fix_image_paths(md_text)

# Convert to HTML
extensions = ['tables', 'fenced_code', 'toc']
html_body = markdown.markdown(md_text, extensions=extensions)

# Wrap in full HTML with CSS styling
html_full = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
    body {{
        font-family: sans-serif;
        font-size: 10pt;
        line-height: 1.5;
        margin: 20px;
        color: #222;
    }}
    h1 {{
        font-size: 16pt;
        color: #1a237e;
        border-bottom: 2px solid #1a237e;
        padding-bottom: 4px;
    }}
    h2 {{
        font-size: 13pt;
        color: #283593;
        margin-top: 20pt;
        border-bottom: 1px solid #ccc;
        padding-bottom: 3px;
    }}
    h3 {{
        font-size: 11pt;
        color: #3949ab;
        margin-top: 14pt;
    }}
    table {{
        border-collapse: collapse;
        width: 100%;
        margin: 10px 0;
        font-size: 9pt;
    }}
    th, td {{
        border: 1px solid #bbb;
        padding: 4px 8px;
        text-align: left;
    }}
    th {{
        background-color: #e8eaf6;
        font-weight: bold;
    }}
    code {{
        background-color: #f0f0f0;
        padding: 1px 3px;
        font-size: 9pt;
        font-family: monospace;
    }}
    pre {{
        background-color: #f5f5f5;
        padding: 10px;
        font-size: 8pt;
        overflow-x: auto;
    }}
    pre code {{
        background-color: transparent;
        padding: 0;
    }}
    img {{
        max-width: 100%;
        height: auto;
        display: block;
        margin: 12px auto;
    }}
    blockquote {{
        border-left: 3px solid #7986cb;
        padding-left: 10px;
        margin-left: 0;
        color: #555;
        font-style: italic;
    }}
    hr {{
        border: none;
        border-top: 1px solid #ccc;
        margin: 20px 0;
    }}
</style>
</head>
<body>
{html_body}
</body>
</html>
"""

# Generate PDF using pymupdf's Story/HTML renderer
story = pymupdf.Story(html=html_full, archive=str(BASE_DIR))
writer = pymupdf.DocumentWriter(str(OUTPUT_PDF))

# A4 page size: 595 x 842 points
mediabox = pymupdf.paper_rect("a4")
where = mediabox + pymupdf.Rect(50, 50, -50, -50)  # margins

more = True
while more:
    dev = writer.begin_page(mediabox)
    more, _ = story.place(where)
    story.draw(dev)
    writer.end_page()

writer.close()
print(f"PDF generated successfully: {OUTPUT_PDF}")
print(f"File size: {OUTPUT_PDF.stat().st_size / 1024:.1f} KB")
