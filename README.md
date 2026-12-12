# Nifty 50 Assistant - fresh setup (about 10 minutes, once)

Every weekday after the market closes (about 4:15 PM IST) GitHub downloads prices, scores the Nifty 50 stocks for short and long term, checks the market and headlines, and updates a web page you open on your phone. Free.
It does NOT update every second, does NOT place orders, and its scores are NOT a chance of profit.

1. Unzip this file (right-click, Extract All).
2. On github.com click + then New repository. Name it nifty-assistant. Public. Leave everything else empty. Create repository.
3. Click "uploading an existing file". From the unzipped folder drag ONLY these 4 files: scanner.py, template.html, tickers.txt, requirements.txt. Commit changes.
4. Click Add file > Create new file. In the name box type .github/workflows/daily.yml (the slashes make folders). Open daily.yml from this package in Notepad, copy everything, paste it into the big box. Commit changes.
5. Settings > Actions > General > Workflow permissions > Read and write permissions > Save.
6. Actions tab > Update Nifty 50 Assistant > Run workflow. Wait for the green tick (about a minute).
7. Settings > Pages > Branch main, folder /docs > Save. After a minute your link appears: https://YOURNAME.github.io/nifty-assistant/
8. Open it on your phone. Use Add to Home Screen.

Use the "My holdings" tab to enter what you bought. The list is saved only in that browser, so use "Backup my list" to keep a copy.
Educational tool only. Not licensed investment advice.
