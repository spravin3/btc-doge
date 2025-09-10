# 🔒 How to Use API Keys Securely

1. **Set up your API keys in a `.env` file at the repo root:**
   - Copy `.env.example` to `.env`:
     ```sh
     cp .env.example .env
     ```
   - Edit `.env` and add your real FRED API key:
     ```
     FRED_API_KEY=your_real_key_here
     ```

2. **Never commit `.env` or secret files to git.**
   - `.gitignore` is set up to prevent this.

3. **How it works:**
   - The code loads the API key from the environment or `.env` file using `python-dotenv`.
   - If the key is missing, you will see an error or prompt.

4. **If deploying or running on a server:**
   - Set the `FRED_API_KEY` environment variable in your deployment environment.

5. **If you accidentally committed a secret:**
   - Change your API key immediately on the provider's website.
   - Remove the secret from git history if needed (see `git filter-branch` or `BFG Repo-Cleaner`).
