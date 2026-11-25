# 默认输出模式1使用 pdfLaTeX，采用 IEEEtran 原生的 Times 字体配置。
# BibTeX 模式2允许自动生成 .bbl；最多重复编译5次以解析文献与交叉引用。
$pdf_mode = 1;
$bibtex_use = 2;
$max_repeat = 5;
# %O 是 latexmk 追加的参数，%S 是主文件；SyncTeX 支持编辑器与 PDF 双向定位。
# nonstopmode 保留完整日志，halt-on-error 遇到真正的编译错误即停止。
$pdflatex = 'pdflatex -synctex=1 -interaction=nonstopmode -file-line-error -halt-on-error %O %S';
# %B 是主文件不带扩展名的名称；BibTeX 读取对应 .aux 并生成 .bbl。
$bibtex = 'bibtex %O %B';
