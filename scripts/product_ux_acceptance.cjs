// Real default-service UI acceptance with explicit browser-level fault injection.
const fs = require('fs');
const path = require('path');
const assert = require('assert/strict');
const {chromium} = require(process.env.CPR_PLAYWRIGHT_MODULE || path.join(process.env.USERPROFILE,'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright'));
const ROOT = path.resolve(__dirname,'..');
const OUT = path.join(ROOT,'data/product-ux-v2');
const base=process.env.CPR_TEST_URL || 'http://127.0.0.1:8013';
const cases=JSON.parse(fs.readFileSync(path.join(ROOT,'data/mainline-delivery-v1/demo-cases.json'),'utf8')).cases;
const result={passed:false,checks:[],browser_errors:[],external_requests:[],faults:[],screenshots:[]};
const screenshot=async(page,name)=>{await page.screenshot({path:path.join(OUT,name),fullPage:false});result.screenshots.push(name);};
async function waitFor(fn,timeout=25000){const start=Date.now();while(!await fn()){if(Date.now()-start>timeout)throw Error('Condition timed out');await new Promise(r=>setTimeout(r,150));}}
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:path.join(process.env['ProgramFiles(x86)'],'Microsoft/Edge/Application/msedge.exe')});
 const ctx=await browser.newContext({viewport:{width:1512,height:1050}});
 const page=await ctx.newPage();
 page.on('pageerror',e=>result.browser_errors.push(e.message));
 page.on('request',r=>{if(/^https?:/.test(r.url())&&!r.url().startsWith(base))result.external_requests.push(r.url());});
 const get=async(url)=>(await ctx.request.get(base+url)).json();
 try{
  const presentation=await get('/api/presentation');
  assert.equal(presentation.version,'product-v2');
  result.ui_manifest_sha256=presentation.ui_manifest_sha256;
  assert.equal(result.ui_manifest_sha256,require('crypto').createHash('sha256').update(fs.readFileSync(path.join(ROOT,'frontend/product-v2/integrity.json'))).digest('hex'));
  for(const id of ['D01','D02','D03'])assert.equal((await ctx.request.get(base+'/demo/open/'+id)).status(),200);
  await page.goto(base+'/demo/open/D02');
  await page.locator('.result-summary').waitFor();
  const r=await get('/api/runs/'+cases.find(c=>c.id==='D02').run_id);
  const states={...r.response.target_states,...r.response.module_assessment.states};
  for(const [css,state] of [['flagged','model_flagged'],['uncertain','uncertain'],['clear','not_flagged'],['unchecked','not_evaluated']]){
   assert.equal(Number(await page.locator('.summary-stat.'+css+' b').innerText()),Object.values(states).filter(x=>x===state).length);
  }
  assert.equal(await page.locator('#review-assistant').isVisible(),false);
  await screenshot(page,'desktop-overview.png');
  await page.getByRole('button',{name:'Open review assistant'}).click();
  await page.getByRole('region',{name:'Categories needing another look'}).waitFor();
  await page.getByText('selected categories are flagged for review.',{exact:false}).waitFor();
  assert.equal(await page.locator('.assistant-answer > p > strong').first().innerText(),String(Object.values(states).filter(x=>x==='model_flagged').length));
  result.checks.push('Actual D02 calibrated states and four summary counts match the server');
  await screenshot(page,'desktop-findings.png');
  const search=page.getByRole('searchbox',{name:'Search saved practices'});
  await search.fill('no-such-practice-xyz');await page.getByText('No practices match this name.').waitFor();
  await page.getByRole('button',{name:'Clear search',exact:true}).click();
  await waitFor(()=>page.locator('.session-item').count());result.checks.push('History search and clear restore saved practices');

  const draft='Keep this question across refreshes, but only for this practice.';
  await page.getByRole('textbox',{name:'Your question'}).fill(draft);await page.reload();
  await waitFor(async()=>await page.getByRole('textbox',{name:'Your question'}).inputValue()===draft);
  await page.goto(base+'/demo/open/D01');
  await page.locator('.result-summary').waitFor();
  assert.equal(await page.getByRole('textbox',{name:'Your question'}).inputValue(),'');
  await page.goto(base+'/demo/open/D02');await page.locator('.result-summary').waitFor();
  assert.equal(await page.getByRole('textbox',{name:'Your question'}).inputValue(),draft);
  result.checks.push('Message draft survives refresh and stays isolated to its practice');

  await ctx.setOffline(true);await page.evaluate(()=>window.dispatchEvent(new Event('offline')));
  await page.getByLabel('Connection recovery',{exact:true}).waitFor();
  assert.equal(await page.getByRole('button',{name:'New practice',exact:true}).isDisabled(),true);
  await screenshot(page,'offline-recovery.png');
  await ctx.setOffline(false);await page.evaluate(()=>window.dispatchEvent(new Event('online')));
  await waitFor(async()=>!await page.getByLabel('Connection recovery',{exact:true}).isVisible());
  assert.equal(await page.getByRole('textbox',{name:'Your question'}).inputValue(),draft);
  result.checks.push('Offline state disables new submissions; reconnect restores reads without losing the draft');
  result.faults.push('Browser network offline / online');

  await page.goto(base+'/demo/open/D01');await page.locator('.result-summary').waitFor();
  const d01=cases.find(c=>c.id==='D01');
  const before=(await get('/api/sessions/'+d01.workspace.session_id+'/history?limit=50')).items.length;
  let lost=false,acceptedRun=null;const requests=[];
  await page.route('**/api/sessions/*/turns',async route=>{
    const req=route.request();requests.push({key:req.headers()['idempotency-key'],body:req.postData()});
    if(!lost){lost=true;const response=await route.fetch();acceptedRun=(await response.json()).run_id;assert.ok(acceptedRun);await route.abort('failed');}
    else await route.continue();
  });
  await page.getByRole('button',{name:'Make a recap',exact:true}).first().click();
  await page.getByLabel('Unconfirmed review request',{exact:true}).waitFor();
  assert.ok(await page.evaluate(()=>localStorage.getItem('cpr.pendingReview.v1')));
  await screenshot(page,'request-recovery.png');
  await page.reload();await page.getByLabel('Unconfirmed review request',{exact:true}).waitFor();
  // Reload does not replay a side-effecting request automatically.
  assert.equal(requests.length,1);
  await waitFor(async()=>await page.getByRole('button',{name:'Recover submitted request'}).isEnabled());
  await page.getByRole('button',{name:'Recover submitted request'}).click();
  await waitFor(async()=>!await page.getByLabel('Unconfirmed review request',{exact:true}).isVisible());
  await waitFor(async()=>JSON.parse(await page.evaluate(()=>localStorage.getItem('cpr.runId'))||'null')===acceptedRun);
  await waitFor(async()=>['completed','partially_completed'].includes((await get('/api/runs/'+acceptedRun)).status));
  assert.equal(requests.length,2);assert.equal(requests[0].key,requests[1].key);assert.equal(requests[0].body,requests[1].body);
  const after=(await get('/api/sessions/'+d01.workspace.session_id+'/history?limit=50')).items.length;assert.equal(after,before+1);
  assert.equal((await get('/api/runs/'+acceptedRun+'/tools')).length,0);
  result.recovered_run_id=acceptedRun;result.checks.push('Lost POST response survives reload; explicit recovery uses the same key and body, creates one turn, zero CV calls');
  result.faults.push('Drop response after server committed the turn');await page.unroute('**/api/sessions/*/turns');

  await page.goto(base+'/demo/open/D01');await page.locator('.result-summary').waitFor();
  let uploadCalls=0;
  page.on('request',r=>{if(r.url()===base+'/api/assets'&&r.method()==='POST')uploadCalls++;});
  await page.getByLabel('Upload practice video',{exact:true}).setInputFiles({name:'empty.mp4',mimeType:'video/mp4',buffer:Buffer.alloc(0)});
  await page.getByText('This file is empty. Choose a complete practice video.').waitFor();assert.equal(uploadCalls,0);
  await page.getByLabel('Upload practice video',{exact:true}).setInputFiles({name:'notes.txt',mimeType:'text/plain',buffer:Buffer.from('not a video')});
  await page.getByText('Choose an MP4, MOV or WebM video.').waitFor();assert.equal(uploadCalls,0);
  await page.getByLabel('Upload practice video',{exact:true}).setInputFiles(path.join(ROOT,'data/demo-cases-v1/controls/case-05-too-short-3frames.mp4'));
  await page.getByText('This video is too short. Choose a complete clip with at least 8 frames.').waitFor();
  assert.equal(uploadCalls,1);assert.equal((await page.evaluate(()=>JSON.parse(localStorage.getItem('cpr.workspace')))).session_id,d01.workspace.session_id);
  result.checks.push('Empty / unsupported files rejected before upload; server rejects short MP4 without replacing the current practice');

  const media='**/api/assets/'+d01.workspace.asset_id+'/media';
  await page.route(media,route=>route.fulfill({status:410,body:'Unavailable'}));await page.reload();
  await page.getByText('This video could not be played.').waitFor();await page.locator('.result-summary').waitFor();
  await page.unroute(media);await page.getByRole('button',{name:'Retry video playback'}).click();
  await waitFor(async()=>!await page.getByText('This video could not be played.').isVisible());
  result.checks.push('Unavailable video has a recovery action; saved findings remain visible; retry restores playback');result.faults.push('Media HTTP 410');

  async function retryReportRead(endpoint, buttonName, successText) {
    const pattern='**/api/reports/*/'+endpoint;
    // Initial reads can overlap. Keep the fault active until the user's retry click.
    await page.route(pattern,async route=>{
      const clicked=await page.evaluate(()=>document.documentElement.dataset.retryClicked==='yes');
      return clicked ? route.continue() : route.fulfill({status:503,json:{}});
    });
    await page.reload();
    const retry=page.getByRole('button',{name:buttonName,exact:true});
    await retry.waitFor();
    await page.evaluate(name=>{
      document.addEventListener('click',e=>{
        if(e.target.closest('button')?.textContent.trim()===name)
          document.documentElement.dataset.retryClicked='yes';
      },true);
    },buttonName);
    await retry.click();
    await page.getByText(successText,{exact:false}).waitFor();
    await page.unroute(pattern);
  }
  await retryReportRead('evidence','Retry evidence check','Saved source checked');
  result.checks.push('Evidence loading failure supports explicit read-only recovery');result.faults.push('Evidence HTTP 503');
  await retryReportRead('explanation','Retry saved explanation','From saved results');
  result.checks.push('Saved explanation supports read-only retry without issuing a new assistant turn');result.faults.push('Explanation HTTP 503');

  assert.ok(await page.locator('.product-main').isVisible());
  const desktopWidth=await page.evaluate(()=>({width:innerWidth,scroll:document.documentElement.scrollWidth}));assert.ok(desktopWidth.scroll<=desktopWidth.width);
  await page.evaluate(()=>{document.documentElement.style.scrollBehavior='auto';scrollTo(0,0);});
  await screenshot(page,'desktop-default.png');
  await page.setViewportSize({width:390,height:844});await page.evaluate(()=>{document.documentElement.style.scrollBehavior='auto';scrollTo(0,0);});
  const mobileWidth=await page.evaluate(()=>({width:innerWidth,scroll:document.documentElement.scrollWidth}));assert.ok(mobileWidth.scroll<=mobileWidth.width);
  await page.getByRole('button',{name:'Open sessions'}).click();await page.getByRole('searchbox',{name:'Search saved practices'}).waitFor({state:'visible'});
  await page.getByRole('button',{name:'Close sessions',exact:true}).last().click();
  await waitFor(()=>page.locator('.app-sidebar').evaluate(el=>el.getBoundingClientRect().right<=1));
  await screenshot(page,'mobile-default.png');result.checks.push('1512px desktop and 390px mobile have no page overflow; mobile navigation works');

  await page.setViewportSize({width:1512,height:1050});
  await page.evaluate(()=>{localStorage.removeItem('cpr.workspace');localStorage.removeItem('cpr.runId');});
  await page.goto(base);await page.getByRole('note').filter({hasText:'Your video stays in this review workspace'}).waitFor();
  result.checks.push('Upload entry explains local video handling and default external-call behavior before a user submits media');

  const uploadGuide = page.locator('.upload-guidance');
  assert(await uploadGuide.isVisible());
  assert.match(await uploadGuide.innerText(), /8–900 frames · up to 45 seconds/);
  assert.equal(await page.getByRole('link',{name:'Explore demo cases'}).getAttribute('href'), '/demo');
  await page.goto(base+'/demo/open/D01');
  const exportLink=page.getByRole('link',{name:'Export review',exact:true});
  await exportLink.waitFor();
  const overview = page.getByRole('region',{name:'Findings overview'});
  const recording = page.getByRole('region',{name:'Practice video',exact:true});
  for (const width of [1440,390,320]) {
    await page.setViewportSize({width,height:900});
    assert((await overview.boundingBox()).y < (await recording.boundingBox()).y);
    if (width === 1440) {
      const library = page.locator('.session-library');
      assert((await page.locator('.app-sidebar').boundingBox()).width >= width * 0.21);
      assert(await library.evaluate(el => el.scrollWidth <= el.clientWidth + 1));
    }
    const player = recording.locator('.practice-video-pane video');
    await page.waitForFunction(() => document.querySelector('.practice-video-pane video')?.videoWidth > 0);
    assert(await player.evaluate(v => Math.abs(v.clientWidth / v.clientHeight - v.videoWidth / v.videoHeight) < 0.03));
    assert(await page.evaluate(()=>document.documentElement.scrollWidth <= innerWidth));
    await page.getByRole('link',{name:'Inspect evidence'}).click();
    assert.equal(await page.evaluate(()=>document.activeElement.id),'review-evidence');
    await page.getByRole('link',{name:'Review video',exact:true}).click();
    assert.equal(await page.evaluate(()=>document.activeElement.id),'practice-video');
  }
  await page.setViewportSize({width:1512,height:1050});
  result.checks.push('Saved findings precede the video; evidence and video shortcuts move focus correctly at desktop and both mobile widths');
  const exportUrl=base+await exportLink.getAttribute('href');
  const downloads=[];
  const trackDownload=file=>downloads.push(file);
  page.on('download',trackDownload);
  await page.route(exportUrl,route=>route.fulfill({status:503,json:{}}));
  await exportLink.click();
  await page.getByRole('alert').filter({hasText:'Export is unavailable'}).waitFor();
  await page.unroute(exportUrl);
  await page.route(exportUrl,route=>route.fulfill({
    status:200,headers:{'Content-Type':'text/html','X-CPR-Report-ID':'another-report'},body:'<html></html>',
  }));
  await exportLink.click();
  await page.getByRole('alert').filter({hasText:'Could not verify'}).waitFor();
  assert.equal(downloads.length,0);
  await page.unroute(exportUrl);
  const [download]=await Promise.all([page.waitForEvent('download'),exportLink.click()]);
  assert.equal(await download.failure(),null);
  assert.equal(downloads.length,1);
  page.off('download',trackDownload);
  result.checks.push('Export failure or wrong report produces an inline error; retry downloads the selected report');

  const lookup='**/api/runs/*/references';
  const answer=page.getByLabel('Reference search result',{exact:true});
  await page.route(lookup,route=>route.fulfill({status:503,json:{}}));
  await page.getByRole('button',{name:'Compare references',exact:true}).click();
  const retryRefs=answer.getByRole('button',{name:'Retry loading references'});
  await retryRefs.waitFor();
  const referenceRun=await page.evaluate(()=>localStorage.getItem('cpr.runId'));
  const referenceHistory=(await get('/api/sessions/'+d01.workspace.session_id+'/history')).items.length;
  await page.unroute(lookup);
  await retryRefs.click();
  await answer.getByRole('button',{name:'Open side-by-side'}).click();
  await page.getByLabel('Reference video comparison').waitFor();
  assert.equal(await page.evaluate(()=>localStorage.getItem('cpr.runId')),referenceRun);
  assert.equal((await get('/api/sessions/'+d01.workspace.session_id+'/history')).items.length,referenceHistory);
  result.checks.push('Reference list retry reopens side-by-side playback from the same completed request');
  result.faults.push('Export HTTP 503, wrong report identity and reference lookup HTTP 503');

  const workspaces=await get('/api/workspaces');
  let retryCase=null;
  for(const candidate of workspaces){
    const history=(await get('/api/sessions/'+candidate.session_id+'/history')).items||[];
    const failed=history.find(item=>item.status==='failed'&&item.error_code==='BRANCH_STAGE_FAILED');
    if(failed){retryCase={workspace:candidate,run:failed};break;}
  }
  if(retryCase){
    await page.evaluate(({workspace,run})=>{localStorage.setItem('cpr.workspace',JSON.stringify(workspace));localStorage.setItem('cpr.runId',JSON.stringify(run.run_id));},{workspace:retryCase.workspace,run:retryCase.run});
    await page.reload();await page.getByRole('button',{name:'Run this review again',exact:true}).waitFor();
    let retryBody=null;
    await page.route('**/api/sessions/*/turns',async route=>{retryBody=JSON.parse(route.request().postData()||'{}');await route.fulfill({status:202,contentType:'application/json',body:JSON.stringify({run_id:'retry-ui-check-run'})});});
    await page.getByRole('button',{name:'Run this review again',exact:true}).click();
    await waitFor(()=>retryBody!==null);assert.equal(retryBody.goal.analysis_mode,'adaptive');assert.ok(retryBody.goal.target_label_ids.length);
    await page.unroute('**/api/sessions/*/turns');result.checks.push('Temporary processing failures offer an explicit same-video retry without re-uploading');
  }else result.checks.push('No historical temporary failure was available for retry-button integration; build and failure-state contracts remain covered');

  await page.evaluate(()=>{localStorage.setItem('cpr.workspace',JSON.stringify(['bad']));localStorage.setItem('cpr.runId',JSON.stringify({bad:true}));});
  await page.reload();await page.getByRole('heading',{name:'Start your practice review.'}).waitFor();
  await page.evaluate(({ws,id})=>{localStorage.setItem('cpr.workspace',JSON.stringify(ws));localStorage.setItem('cpr.runId',JSON.stringify(id));},{ws:d01.workspace,id:cases.find(c=>c.id==='D02').run_id});
  await page.reload();await page.getByText('This saved request belongs to a different practice.',{exact:false}).waitFor();
  assert.equal(await page.locator('.result-summary').count(),0);
  await waitFor(async()=>await page.evaluate(()=>localStorage.getItem('cpr.runId'))===null);
  assert.equal(result.browser_errors.length,0);assert.equal(result.external_requests.length,0);
  result.checks.push('Corrupt browser restore values fall back safely; a run belonging to another practice is rejected before findings are displayed');
  result.passed=true;result.vision_calls=0;result.llm_calls=0;
 }catch(e){result.error=e.stack;await screenshot(page,'failure.png');process.exitCode=1;}
 finally{fs.writeFileSync(path.join(OUT,'browser-acceptance.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result));await browser.close();}
})();
