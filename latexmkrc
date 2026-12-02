# latexmk config shared by all LaTeX documents in this repo.
# Usage (from a document's folder, e.g. slides/):  latexmk main.tex
# Clean intermediates:                              latexmk -c
$pdf_mode = 1;                # build with pdflatex
$aux_dir = 'build';           # .aux/.log/.nav/... go here (gitignored)
$out_dir = '.';               # final PDF stays next to main.tex
$emulate_aux = 1;
@default_files = ('main.tex');
$pdflatex = 'pdflatex -interaction=nonstopmode -file-line-error -synctex=1 %O %S';
