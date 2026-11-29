// Run from the repository root against an isolated product service. Creates two practices.
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs');
const {createHash} = require('node:crypto');
const {chromium} = require(process.env.CPR_PLAYWRIGHT_MODULE || path.join(
  process.env.USERPROFILE, '.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright',
));
const base = process.env.CPR_TEST_URL;
if (!base) throw Error('Set CPR_TEST_URL to the isolated product service.');
const video = path.resolve('workspaces/m5-cascade-v1/data/public_cpr/rgb-acceptance-v1/records/SupC04--r00--ch0/video.mp4');
const unavailable = route => route.fulfill({status:503, json:{}});

async function main() {
  const browser = await chromium.launch({headless:true, executablePath:path.join(
    process.env['ProgramFiles(x86)'], 'Microsoft/Edge/Application/msedge.exe',
  )});
  try {
    const page = await browser.newPage();
    const presentation = await (await page.request.get(base + '/api/presentation')).json();
    const fingerprint = createHash('sha256').update(fs.readFileSync('frontend/product-v2/integrity.json')).digest('hex');
    assert.equal(presentation.ui_manifest_sha256, fingerprint);
    const errors = [];
    let turns = 0;
    page.on('pageerror', e => errors.push(e.message));
    page.on('request', r => { if (r.method()==='POST' && r.url().endsWith('/turns')) turns++; });
    const choose = page.getByRole('button', {name:'Choose video', exact:true});
    const start = page.getByRole('button', {name:'Start review', exact:true});
    const input = page.getByLabel('Upload practice video', {exact:true});
    const budget = page.getByLabel('Time limit', {exact:true});
    const partial = page.getByRole('checkbox', {name:/Allow a partial review/});
    const session = () => page.evaluate(() => JSON.parse(localStorage.getItem('cpr.workspace'))?.session_id);

    await page.route('**/api/capabilities', unavailable);
    await page.goto(base);
    await page.getByLabel('Connection recovery', {exact:true}).waitFor();
    assert.equal(await choose.isDisabled(), true);
    await page.unroute('**/api/capabilities');
    await choose.click({trial:true, timeout:25000});

    await input.setInputFiles(video);
    await start.click({trial:true, timeout:90000});
    const first = await session();
    await page.locator('.review-options summary').click();
    await budget.selectOption('180');
    await partial.check();

    await page.route('**/api/sessions/*/context*', unavailable);
    await input.setInputFiles(video);
    await page.waitForFunction(id => {
      const ws = JSON.parse(localStorage.getItem('cpr.workspace'));
      return ws && ws.session_id !== id;
    },first,{timeout:90000});
    const second = await session();
    const retry = page.getByRole('button',{name:'Retry source check',exact:true});
    await retry.waitFor();
    assert.equal(await start.isDisabled(), true);
    assert.equal(await partial.isChecked(), false);
    assert.equal(await budget.inputValue(), '900');
    await page.unroute('**/api/sessions/*/context*');
    await retry.click();
    await start.click({trial:true});
    assert.equal(await session(), second);
    assert.equal(turns, 0);
    assert.deepEqual(errors, []);
    fs.writeFileSync('data/product-ux-v2/readiness.json', JSON.stringify({
      passed:true, ui_manifest_sha256:fingerprint, browser_errors:errors, submitted_turns:turns,
      checks:['Upload recovers when capabilities return', 'New practice starts with full review and default time limit',
        'Unverified source blocks analysis and can be retried in the same practice'],
    }, null, 2));
    console.log('Passed: capability recovery, per-practice consent and budget, bound source retry, zero review submissions.');
  } finally {
    await browser.close();
  }
}
main().catch(e => {console.error(e); process.exitCode=1;});
