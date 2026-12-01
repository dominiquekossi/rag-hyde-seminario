export PATH := /var/lib/flatpak/runtime/org.freedesktop.Sdk.Extension.texlive/x86_64/25.08/3597003835099973c696eca7737c2ee91424abd027b1a8c9708c5216ae98920e/files/bin/x86_64-linux:$(PATH)

filename=documento

all: compile

compile:
	@echo "Compilando documento..."
	pdflatex -interaction=nonstopmode $(filename).tex
	bibtex $(filename) || true
	makeglossaries $(filename) || true
	makeindex $(filename) || true
	pdflatex -interaction=nonstopmode $(filename).tex
	pdflatex -interaction=nonstopmode $(filename).tex
	@echo "Processo finalizado com sucesso!"

clean:
	@echo -n "Limpando arquivos auxiliares...\n"
	@rm -f *.out *.aux *.alg *.acr *.dvi *.gls *.log *.bbl *.blg *.ntn *.not *.lof *.lot *.toc *.loa *.lsg *.nlo *.nls *.ilg *.ind *.ist *.glg *.glo *.xdy *.acn *.idx *.loq *~
	@rm -f $(filename).pdf
	@echo "Processo finalizado com sucesso!"
