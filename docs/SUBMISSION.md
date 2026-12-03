# Submission and repository checklist

Guidelines can change. Recheck the official pages immediately before submission.

## Journal of Computational Finance

Official Risk Journals guidelines: https://www.risk.net/static/risk-journals-submission-guidelines

1. Create or sign in to an Editorial Express account and select **Journal of Computational Finance**.
2. Upload the anonymous English manuscript PDF as the main paper. Do not include author names or affiliations in that PDF.
3. Complete `submission/jcf/JCF_Title_Page.docx` with the authors’ postal addresses and contact details.
4. Upload the separate title page, the four clearly numbered vector figures in `submission/jcf/figures/`, and `JCF_Figure_and_Table_Legends.docx` as requested by the submission form.
5. Use `NN-SDE_JCF_Cover_Letter.docx` as the editable cover letter. Confirm originality, author approval, and non-concurrent submission statements before signing.
6. Enter the abstract exactly as shown in the manuscript (within the required 150–200-word range), five keywords, and four Key messages of at most 85 characters each.
7. Retain the Declarations of Interest, Acknowledgements, data/code statement, and AI-use disclosure.
8. If invited to supply source files, provide the same LaTeX version used to create the submitted PDF.

## arXiv

Official guides: https://info.arxiv.org/help/submit/index.html and https://info.arxiv.org/help/submit_tex.html

1. Use `submission/arxiv/` in this repository (also shipped as the standalone `NN-SDE_arXiv_作者版.zip`). Its `main.tex` already uses `\anonymousfalse` and includes both authors. arXiv does not accept anonymous submissions, so do not upload the journal manuscript as-is. Zip the contents of `submission/arxiv/` before uploading.
2. Start a new arXiv submission and upload the ZIP as TeX/LaTeX source. Do not upload only a TeX-generated PDF when source is available.
3. In **Check Files**, select `main.tex` as Top-Level TeX and `pdflatex` as compiler. Delete only files you know are unnecessary; the package itself contains only required source and figures.
4. Preview the arXiv-generated PDF and check author names, equations, all four figures, tables, and references.
5. Enter title, abstract, authors, and subject metadata. A quantitative-finance category such as `q-fin.CP` is a natural first choice; confirm the final category yourself.
6. First-time submitters normally require endorsement under arXiv's current policy: register with an institutional email, claim any papers you already own on arXiv, or send the endorsement-request link that arXiv emails you to an established author in the field. Complete the license and submission agreement, then perform the final submission only after preview verification.
7. After arXiv issues an identifier, update the repository citation metadata in a later commit; no identifier is assumed in this archive.

## GitHub

Official file guidance: https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository and https://docs.github.com/en/repositories/working-with-files/managing-files/working-with-large-files

1. Unzip the research archive. The repository root is `nn-sde-option-pricing/`.
2. Before publishing, review the data-rights and citation notes in `docs/DATA_AVAILABILITY.md` and run a credentials/secret scan.
3. Create an empty GitHub repository, preferably named `nn-sde-option-pricing`. Do not initialize it with a conflicting README if you plan to push this archive’s main branch.
4. From the unpacked repository root, run:

```bash
git init
git add .
git status
git commit -m "Initial research archive"
git branch -M main
git remote add origin YOUR_REPOSITORY_URL
git push -u origin main
```

Replace `YOUR_REPOSITORY_URL` locally with the repository URL shown by GitHub; never embed credentials or access tokens in the remote URL or committed files.

5. If you commit a regenerated quote-level table, check its size against GitHub’s per-file limit first; use Git LFS or a Release attachment for files that exceed it.
6. Review the rendered README, CSV visibility, paper source, and release permissions on GitHub. Add the actual repository URL and any issued DOI/arXiv identifier to `CITATION.cff` only after they exist.

The current environment cannot sign in to your accounts or create the remote journal, arXiv, or GitHub submissions for you.
