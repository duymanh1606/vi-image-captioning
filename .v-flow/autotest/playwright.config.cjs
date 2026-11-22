// V Flow workspace; edit freely. Engine: Microsoft Playwright.
module.exports = { testDir: './tests', outputDir: './test-results', use: { headless: true }, reporter: [['list'], ['html', { open: 'never', outputFolder: './playwright-report' }]] };
