"""Rebuild manuscript architecture assets with labels matching the TDAS cohort.

The archived vector artwork preserves the original layout. Only specified text
is replaced; numerical panels are rebuilt by each package's manuscript command.
Appendix module diagrams remain editable TikZ in the manuscript figures folder.
Run from any directory: python scripts/update_module_diagrams.py
"""
from pathlib import Path
import json
import pymupdf

ROOT = Path(__file__).resolve().parents[1]


def build(package, asset, provenance_file, replacements):
    provenance = json.loads(provenance_file.read_text())
    record = next(x for x in provenance if x['asset'] == asset) if isinstance(provenance, list) else provenance
    source = pymupdf.open(ROOT / record['source'])
    clip = pymupdf.Rect(record['clip'])
    doc = pymupdf.open()
    page = doc.new_page(width=clip.width, height=clip.height)
    page.show_pdf_page(page.rect, source, 0, clip=clip)
    labels = []
    for old, new, size, count in replacements:
        matches = page.search_for(old)
        assert len(matches) == count, (old, matches)
        for rect in matches:
            page.add_redact_annot(rect, fill=(1, 1, 1))
            labels.append((rect, new, size))
    page.apply_redactions(images=0, graphics=0)
    for rect, new, size in labels:
        # Reuse the original baseline area and stay inside its available width.
        remaining = page.insert_textbox(rect + (0, -1, 0, 3), new, fontsize=size, fontname='helv')
        assert remaining >= 0, (new, remaining)
    output = ROOT / package / 'manuscript_assets' / asset
    doc.save(output, garbage=4, deflate=True)
    record['label_update'] = {
        'script': 'scripts/update_module_diagrams.py',
        'date': '2026-11-16',
        'reason': 'Match learned-only HPC inputs and single-action MOTOR in manuscript cohort',
        'replacements': [{'old': old, 'new': new} for old, new, _, _ in replacements],
    }
    provenance_file.write_text(json.dumps(provenance, indent=2) + '\n')
    print(output)


if __name__ == '__main__':
    build('four_module_network', 'figure4_architecture.pdf',
          ROOT / 'four_module_network/manuscript_assets/provenance.json', [
              ('+ sensory features', '(learned input only)', 8, 2),
              ('visual message', 'PPO message', 8, 1),
          ])
    build('two_module_network', 'figure2_architecture.pdf',
          ROOT / 'two_module_network/manuscript_assets/provenance.json', [
              ('planning actions from sensory forecasts', 'choosing actions from sensory forecasts', 9, 1),
          ])
