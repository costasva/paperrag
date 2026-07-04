"""Extract a single paper into VLM-ready, page-aligned artifacts (docling).

One docling pass produces, per paper, an inspectable folder:

  extracted/<paper-stem>/
    document.md              # docling Markdown (structure, formula placeholders)
    manifest.json            # everything keyed by page number
    text/page-NNN.txt        # plain text per page
    pages/page-NNN.png       # full-page render (VLM context)
    figures/p<page>-fig<n>.png   # figure/picture crops
    equations/p<page>-eq<n>.png  # equation crops

The figure/equation crops plus the matching pages/page-NNN.png are exactly the
inputs the VLM step will consume (regional crop + full-page context).

OCR is off (arXiv PDFs have a real text layer) and formula *enrichment* is off
(we capture equations as image crops, not LaTeX), which keeps it fast.

Run:
    uv run extract_paper.py collections/arxiv-rag/papers/<file>.pdf
    uv run extract_paper.py <file>.pdf -c IGTI          # into collections/IGTI/extracted/
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from paperrag.collection import resolve

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import DocItemLabel


def build_converter(scale: float) -> DocumentConverter:
    opts = PdfPipelineOptions()
    opts.do_ocr = False                 # arXiv PDFs have a real text layer
    opts.do_formula_enrichment = False  # we crop equations as images, not LaTeX
    opts.generate_page_images = True    # need page rasters for full-page renders
    opts.images_scale = scale           # render/crop resolution multiplier
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


def extract(pdf_path: Path, out_root: Path, scale: float,
            converter: DocumentConverter | None = None) -> None:
    out_dir = out_root / pdf_path.stem
    text_dir = out_dir / "text"
    pages_dir = out_dir / "pages"
    fig_dir = out_dir / "figures"
    eq_dir = out_dir / "equations"
    for d in (text_dir, pages_dir, fig_dir, eq_dir):
        d.mkdir(parents=True, exist_ok=True)

    # A caller batching many papers passes one converter to avoid re-init per file.
    converter = converter or build_converter(scale)
    doc = converter.convert(pdf_path).document

    # --- whole-document Markdown (structured text, with formula placeholders) ---
    (out_dir / "document.md").write_text(doc.export_to_markdown(), encoding="utf-8")

    # --- walk items once: collect per-page text, figure crops, equation crops ---
    page_text: dict[int, list[str]] = defaultdict(list)
    figures_by_page: dict[int, list[str]] = defaultdict(list)
    equations_by_page: dict[int, list[str]] = defaultdict(list)
    fig_counter: dict[int, int] = defaultdict(int)
    eq_counter: dict[int, int] = defaultdict(int)

    for item, _level in doc.iterate_items():
        if not getattr(item, "prov", None):
            continue
        page_no = item.prov[0].page_no
        label = getattr(item, "label", None)

        if label == DocItemLabel.PICTURE:
            fig_counter[page_no] += 1
            name = f"p{page_no:03d}-fig{fig_counter[page_no]}.png"
            img = item.get_image(doc)
            if img is not None:
                img.save(fig_dir / name)
                figures_by_page[page_no].append(f"figures/{name}")
        elif label == DocItemLabel.FORMULA:
            eq_counter[page_no] += 1
            name = f"p{page_no:03d}-eq{eq_counter[page_no]}.png"
            img = item.get_image(doc)
            if img is not None:
                img.save(eq_dir / name)
                equations_by_page[page_no].append(f"equations/{name}")
        elif getattr(item, "text", None):
            page_text[page_no].append(item.text)

    # --- full-page renders + per-page text files ---
    manifest_pages = []
    for page_no in sorted(doc.pages):
        page = doc.pages[page_no]

        render_rel = None
        if page.image is not None and page.image.pil_image is not None:
            render_name = f"page-{page_no:03d}.png"
            page.image.pil_image.save(pages_dir / render_name)
            render_rel = f"pages/{render_name}"

        text = "\n".join(page_text.get(page_no, []))
        text_name = f"page-{page_no:03d}.txt"
        (text_dir / text_name).write_text(text, encoding="utf-8")

        manifest_pages.append({
            "page": page_no,
            "render": render_rel,
            "text": f"text/{text_name}",
            "figures": figures_by_page.get(page_no, []),
            "equations": equations_by_page.get(page_no, []),
        })

    n_fig = sum(len(v) for v in figures_by_page.values())
    n_eq = sum(len(v) for v in equations_by_page.values())
    manifest = {
        "paper": pdf_path.name,
        "stem": pdf_path.stem,
        "n_pages": len(doc.pages),
        "n_figures": n_fig,
        "n_equations": n_eq,
        "scale": scale,
        "pages": manifest_pages,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2),
                                           encoding="utf-8")

    print(f"Paper:     {pdf_path.name}")
    print(f"Pages:     {len(doc.pages)}")
    print(f"Figures:   {n_fig}")
    print(f"Equations: {n_eq}")
    print(f"Output:    {out_dir}/")
    print("  document.md, manifest.json")
    print(f"  text/   pages/   figures/   equations/")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract one paper into page-aligned VLM-ready artifacts.")
    parser.add_argument("pdf", type=Path, help="Path to a single PDF file")
    parser.add_argument("-c", "--collection", default=None,
                        help="collection name (default: $PAPERRAG_COLLECTION or arxiv-rag)")
    parser.add_argument("-o", "--out-dir", type=Path, default=None,
                        help="Root output directory (default: collections/<collection>/extracted)")
    parser.add_argument("--scale", type=float, default=2.0,
                        help="Render/crop resolution multiplier (default: 2.0)")
    args = parser.parse_args()

    if not args.pdf.exists():
        parser.error(f"file not found: {args.pdf}")

    out_dir = args.out_dir or resolve(args.collection).extracted
    extract(args.pdf, out_dir, args.scale)


if __name__ == "__main__":
    main()
