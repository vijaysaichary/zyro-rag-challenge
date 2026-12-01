# Zyro Dynamics HR Help Desk

A Streamlit app that answers questions using the HR policy PDFs in this repository. Policy search runs locally; Groq is used to write the answer.

## Run locally

1. Create a `.env` file containing `GROQ_API_KEY=your-key`.
2. Install the app dependencies with `python -m pip install -r requirements.txt`.
3. Start the app with `python -m streamlit run app.py`.

The `.env` file is ignored by Git and must not be committed.

## Deploy on Streamlit Community Cloud

Use this repository, branch `main`, and entrypoint `app.py`. In the app settings, add `GROQ_API_KEY` under **Secrets**. Do not put the key in a committed file. Commits pushed to the connected GitHub branch are deployed by Community Cloud.

For the optional notebook dependencies, install `requirements-notebook.txt` instead of `requirements.txt`.
