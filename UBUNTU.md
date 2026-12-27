# Centurion-100 on Ubuntu: every command, copy-paste

Works from any folder: every step uses `~` (your home folder) so it doesn't matter where your terminal starts.
Tested against this repo's real scripts (`pyproject.toml`, `app/package.json`, `.github/workflows/*`).
Ubuntu 22.04 and 24.04.

---

## 1. Install the tools (once)

```bash
sudo apt update
sudo apt install -y git curl wget python3 python3-venv python3-pip

# GitHub CLI (official apt repo)
sudo mkdir -p -m 755 /etc/apt/keyrings
wget -qO- https://cli.github.com/packages/githubcli-archive-keyring.gpg | sudo tee /etc/apt/keyrings/githubcli-archive-keyring.gpg > /dev/null
sudo chmod go+r /etc/apt/keyrings/githubcli-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main" | sudo tee /etc/apt/sources.list.d/github-cli.list > /dev/null
sudo apt update && sudo apt install -y gh

# Node.js 22 (for the desktop app)
curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -
sudo apt install -y nodejs

# Needed to double-click/run AppImages (24.04 uses libfuse2t64, 22.04 uses libfuse2)
sudo apt install -y libfuse2t64 || sudo apt install -y libfuse2
```

## 2. Sign in to GitHub (once)

```bash
gh auth login          # choose: GitHub.com → HTTPS → Login with a web browser
gh auth setup-git      # lets plain `git push` use the same login
git config --global user.name  "Your Name"
git config --global user.email "60046480+Normansrule@users.noreply.github.com"
```

## 3. Turn on the website (once, this fixes the "Pages not set up" error)

```bash
gh api -X POST repos/Normansrule/centurion-100/pages -f build_type=workflow
gh workflow run pages.yml -R Normansrule/centurion-100
gh run watch -R Normansrule/centurion-100 $(gh run list -R Normansrule/centurion-100 -w pages.yml -L 1 --json databaseId -q '.[0].databaseId')
```

When it finishes, the site is at **https://normansrule.github.io/centurion-100/**.
(If the first command says the site already exists, that's fine: just run the other two.)

## 4. Get the code

```bash
cd ~ && gh repo clone Normansrule/centurion-100
cd ~/centurion-100
```

Already cloned? Update it instead: `cd ~/centurion-100 && git pull`

## 5. Run the model in Python

```bash
cd ~/centurion-100
python3 -m venv ~/centurion-venv
source ~/centurion-venv/bin/activate          # run this again in every new terminal
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

pytest -q                                      # 10 tests
python -m centurion info                       # 567B budget, KV cache, layer map
python -m centurion info --preset centurion-x
python -m centurion train --steps 600          # ~20–40 min on a laptop CPU → checkpoints/Centurion-100-tiny.pt
python -m centurion lens      checkpoints/Centurion-100-tiny.pt "The capital of France is "
python -m centurion generate  checkpoints/Centurion-100-tiny.pt "count: 41 42 "
python -m centurion speculate checkpoints/Centurion-100-tiny.pt "abc: def"
python -m centurion report    checkpoints/Centurion-100-tiny.pt "17 + 25 = "
python -m centurion ablate    checkpoints/Centurion-100-tiny.pt "The cow says moo."
python -m centurion train --preset centurion-x-tiny --steps 600   # the upgraded variant
```

Refresh the website data and README animations from your own trained model:

```bash
cd ~/centurion-100 && source ~/centurion-venv/bin/activate
python -m centurion export checkpoints/Centurion-100-tiny.pt   # → docs/data/traces.json + traces.js
python scripts/make_media.py                                   # → media/*.svg
python -m centurion webexport checkpoints/Centurion-100-tiny.pt --steps 1700   # → docs/data/model-*.js for the Live lab
pip install markdown && python scripts/make_learn.py           # GUIDE.md → docs/learn.html
```

## 6. Preview the website locally

```bash
cd ~/centurion-100 && python3 -m http.server 8000 -d docs
# open http://localhost:8000 in your browser, Ctrl+C to stop
```

## 7. Run and build the desktop app

```bash
cd ~/centurion-100/app
npm ci                       # install Electron + electron-builder
npm start                    # opens the app window (needs a desktop session)
npm run dist:linux           # → app/dist/Centurion-Explorer-*-linux-x86_64.AppImage and *.deb
chmod +x dist/*.AppImage && ./dist/*.AppImage
sudo apt install -y ./dist/*.deb             # or install the .deb
```

Optional check that the explorer loads with no errors (same test CI runs):

```bash
cd ~/centurion-100/app && npm install --no-save playwright && npx playwright install --with-deps chromium && npm run smoke
```

Windows and macOS builds can't be made on Ubuntu; the release workflow (step 9) builds them on GitHub.

## 7b. Rebuild the 3D tower and its renders (only if you change it)

The 3D view's source is `web3d/src/tower3d.js` (milestones for the progress board are at the top).

```bash
cd ~/centurion-100/web3d && npm ci && npm run build      # → docs/assets/tower3d.js
cd ~/centurion-100 && npm install --no-save playwright && npx playwright install --with-deps chromium
source ~/centurion-venv/bin/activate && pip install pillow
sudo apt install -y ffmpeg                               # optional, for media/3d-spin.mp4
node scripts/render_3d.js                                # → media/3d-*.png, 3d-spin.gif
```

## 8. Save and publish your changes

```bash
cd ~/centurion-100
git status
git add -A
git commit -m "Describe what you changed"
git push
```

Pushing to `main` runs the tests (CI) and redeploys the website automatically when `docs/` changes.
Watch it: `gh run list -R Normansrule/centurion-100 -L 5`

## 9. Publish a new desktop release (v1.0.0 already exists, so use the next number)

```bash
cd ~/centurion-100
NEW=1.0.1
(cd app && npm version $NEW --no-git-tag-version)   # file names come from app/package.json
git add app/package.json app/package-lock.json
git commit -m "Release v$NEW"
git push
git tag v$NEW && git push origin v$NEW            # this starts the Windows + macOS + Linux build
gh run watch -R Normansrule/centurion-100 $(gh run list -R Normansrule/centurion-100 -w release.yml -L 1 --json databaseId -q '.[0].databaseId')
gh release view v$NEW -R Normansrule/centurion-100
```

Rebuild an existing release without a new tag: `gh workflow run release.yml -R Normansrule/centurion-100 -f tag=v1.0.0`

---

## Only for starting a brand-new repo from scratch

You don't need this for Centurion-100 (it already exists). It's how to publish a copy as a new repo:

```bash
cd ~ && cp -r centurion-100 my-centurion && cd ~/my-centurion
rm -rf .git && git init -b main && git add -A && git commit -m "First commit"
gh repo create my-centurion --public --source=. --push
gh api -X POST repos/$(gh api user -q .login)/my-centurion/pages -f build_type=workflow
```

Then update the GitHub links in `README.md`, `docs/index.html`, `app/main.js` and the `publish` block in `app/package.json` to the new repo name.
