$pdf_mode = 5;  # Use xelatex for PDF generation
$xelatex = 'xelatex -interaction=nonstopmode -synctex=1 %O %S';
$bibtex_use = 0;  # No bibtex needed (manual thebibliography)
$clean_ext = 'aux fdb_latexmk fls log out synctex.gz toc';
