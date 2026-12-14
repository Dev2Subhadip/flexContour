# flexContour (hosted copy)

Web-hosted variant of flexContour: turns Flexiness pressure-sensor recordings into spatial pressure
maps, synchronized time histories and animations. The calculations are identical to the local tool
(`flexcontour/` is an unmodified copy); only file handling and sign-in differ.

| | Local tool | This copy |
|---|---|---|
| Recording, SOC, mask, project | read from a path on your PC | uploaded in the browser |
| Exports | written to a folder | offered as downloads |
| Access | your PC only | sign-in |

Uploads and exports are kept in a temporary folder that belongs to one browser session. Nothing is
written into the repository folder. A project file refers to its recording by file name: open the
project, then upload the recording it names (its content is checked against the saved fingerprint).

## Host it from GitHub (Streamlit Community Cloud)

GitHub stores the code; it cannot run a Python app. Community Cloud runs it straight from the repo.

1. Upload the contents of this folder to a **private** GitHub repository (`app.py` at the top level).
2. Go to <https://share.streamlit.io>, sign in with the GitHub account, **Create app**, pick the
   repository, branch `main`, main file `app.py`. Choose Python 3.12 under *Advanced settings*.
3. After it deploys: **Share** → keep the app **private** and add the e-mail addresses of the people
   who may open it. They must sign in with that address before the app loads.

That is enough for login-protected access. Every later upload to the repo redeploys the app.

## Optional: sign-in inside the app

For a second gate, or on a host without its own access control, the app can require a Google or
Microsoft sign-in. Paste this into the app's **Settings → Secrets** on Community Cloud (never into
the repository):

```toml
allowed_emails = ["first.person@example.com", "second.person@example.com"]

[auth]
redirect_uri = "https://<your-app>.streamlit.app/oauth2callback"
cookie_secret = "<long random string>"
client_id = "<from the identity provider>"
client_secret = "<from the identity provider>"
# Microsoft work accounts:
server_metadata_url = "https://login.microsoftonline.com/<tenant-id>/v2.0/.well-known/openid-configuration"
# Google accounts instead:
# server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
```

`client_id` and `client_secret` come from an app registration with the identity provider (Microsoft
Entra: ask IT; Google: Google Cloud console → OAuth client, type *Web application*). Register the same
`redirect_uri` there. `allowed_emails` is optional; without it any account the provider accepts gets in.

**Without an `[auth]` section the app itself asks for no sign-in** and relies entirely on the host's
access control (step 3). Do not make the app public in that state.

## Run or test on your own PC

```powershell
pip install -r requirements.txt pytest
streamlit run app.py
pytest -q
```

## Limits of hosting

- Recordings are uploaded to the host's servers. Check that this is allowed for your data.
- Uploads are limited to 200 MB per file (Streamlit default).
- Session folders are temporary: download exports and the project file before closing the tab.
- All signed-in users share one server's memory and CPU; a long animation export slows the others.
