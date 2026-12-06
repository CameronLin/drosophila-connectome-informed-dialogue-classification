# GitHub Pages site

The project showcase lives in `docs/`. It is a static, bilingual research page; the result chart and connectome view read small JSON files from `docs/data/` in the browser.

## Publish

1. Push the repository to GitHub using the `main` or `master` default branch.
2. In the repository, open **Settings → Pages**.
3. Under **Build and deployment**, choose **GitHub Actions** as the source.
4. Push a commit to the default branch, or run **Deploy GitHub Pages** from the **Actions** tab.

The workflow in `.github/workflows/deploy-pages.yml` publishes the `docs/` directory. The page derives its source-repository links from the standard `https://OWNER.github.io/REPOSITORY/` project-site URL. The links assume the repository's default branch is `main`; if it is `master`, change `SOURCE_BRANCH` in `docs/site.js`. If you use a custom domain, update `connectRepositoryLinks()` to set the repository URL explicitly.

This site does not run the Python training pipeline or host checkpoints. It presents the saved results and links to the scripts and source records in the repository.
