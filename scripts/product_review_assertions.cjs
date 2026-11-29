const assert = require('node:assert/strict');
const {createHash} = require('node:crypto');
const fs = require('node:fs');

async function verifyReview(page, file, workspace, run, html) {
  const {prediction, classification_claims: claims, target_states: targets, module_assessment: assessment} = run.response;
  const digest = createHash('sha256').update(fs.readFileSync(file)).digest('hex');
  assert.equal(run.session_id, workspace.session_id);
  assert.equal(prediction.asset_id, workspace.asset_id);
  assert.equal(prediction.clip_id, workspace.clip_id);
  assert.equal(prediction.video_sha256, digest);
  const states = {...targets};
  for (const c of claims) states[c.label_id] = assessment?.states[c.label_id] || c.state;
  for (const [style, state] of Object.entries({
    flagged:'model_flagged', clear:'not_flagged', uncertain:'uncertain', unchecked:'not_evaluated',
  })) {
    const displayed = await page.locator('.summary-stat.' + style + ' b').innerText();
    assert.equal(Number(displayed), Object.values(states).filter(s => s === state).length, state);
  }
  const exported = await page.evaluate(source => {
    const doc = new DOMParser().parseFromString(source, 'text/html');
    const provenance = Object.fromEntries([...doc.querySelectorAll('dt')].map(
      key => [key.textContent, key.nextElementSibling?.textContent],
    ));
    const rows = [...doc.querySelectorAll('tbody tr')].map(row =>
      [...row.cells].slice(0,4).map(cell => cell.textContent),
    );
    return {provenance, rows};
  }, html);
  assert.equal(exported.provenance['Report ID'], run.report_id);
  assert.equal(exported.provenance['Video SHA256'], digest);
  const label = {model_flagged:'Model flagged', not_flagged:'Not flagged', uncertain:'Uncertain', not_evaluated:'Not evaluated'};
  const expected = claims.map(c => [
    '#' + c.label_id, c.name, label[c.state], label[assessment?.states[c.label_id]] || 'Not attached',
  ]);
  const byLabel = (a, b) => Number(a[0].slice(1)) - Number(b[0].slice(1));
  assert.deepEqual(exported.rows.sort(byLabel), expected.sort(byLabel));
  return {video_sha256:digest, categories:Object.keys(states).length, export_rows:expected.length,
    raw_flagged:claims.filter(c => c.state === 'model_flagged').map(c => c.label_id),
    review_flagged:Object.keys(states).filter(id => states[id] === 'model_flagged').map(Number),
    uncertain:Object.keys(states).filter(id => states[id] === 'uncertain').map(Number)};
}

module.exports = {verifyReview};
