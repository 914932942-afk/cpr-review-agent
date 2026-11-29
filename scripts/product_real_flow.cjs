// New upload -> real GPU analysis -> refresh recovery -> recap -> HTML export.
// Uses a new practice; does not consume D03 or modify any algorithm profile.
const fs=require('fs');
const path=require('path');
const assert=require('assert/strict');
const {verifyReview}=require('./product_review_assertions.cjs');
const {chromium}=require(process.env.CPR_PLAYWRIGHT_MODULE || path.join(process.env.USERPROFILE,'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright'));
const root=path.resolve(__dirname,'..'),out=path.join(root,'data/product-ux-v2');
const base=process.env.CPR_TEST_URL || 'http://127.0.0.1:8013';
const result={passed:false,browser_errors:[],checks:[],snapshots:[]};
const delay=ms=>new Promise(r=>setTimeout(r,ms));
async function until(fn,ms=30000){const start=Date.now();while(!await fn()){if(Date.now()-start>ms)throw Error('Condition timed out');await delay(1000);}}
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:path.join(process.env['ProgramFiles(x86)'],'Microsoft/Edge/Application/msedge.exe')});
 const ctx=await browser.newContext({viewport:{width:1512,height:1050},acceptDownloads:true});
 fs.writeFileSync(path.join(out,'real-flow.json'),JSON.stringify({passed:false,status:'running',started_at:new Date().toISOString()}));
 const page=await ctx.newPage();page.on('pageerror',e=>result.browser_errors.push(e.message));
 const get=async url=>(await ctx.request.get(base+url)).json();
 try{
  result.ui_manifest_sha256=(await get('/api/presentation')).ui_manifest_sha256;
  assert.equal(result.ui_manifest_sha256,require('crypto').createHash('sha256').update(fs.readFileSync(path.join(root,'frontend/product-v2/integrity.json'))).digest('hex'));
  assert.equal((await get('/api/health')).llm,'disabled');
  await page.goto(base);await until(()=>page.getByRole('button',{name:'New practice',exact:true}).isEnabled());
  let uploadSeen=false;page.on('request',r=>{if(r.url()===base+'/api/assets'&&r.method()==='POST')uploadSeen=true;});
  const video=path.join(root,'workspaces/m5-cascade-v1/data/public_cpr/rgb-acceptance-v1/records/SupC04--r00--ch0/video.mp4');
  await page.getByLabel('Upload practice video',{exact:true}).setInputFiles(video);
  await page.getByLabel('Video upload progress',{exact:true}).waitFor({timeout:15000});
  await until(()=>page.getByRole('button',{name:'Start review',exact:true}).isEnabled(),90000);
  assert.equal(uploadSeen,true);assert.equal(await page.locator('.result-summary').count(),0);
  result.workspace=await page.evaluate(()=>JSON.parse(localStorage.getItem('cpr.workspace')));
  assert.ok(result.workspace.session_id);result.checks.push('New real public video upload is validated; no analysis starts before the user requests it');
  await page.getByRole('button',{name:'Start review',exact:true}).click();
  await page.getByLabel('Analysis progress',{exact:true}).waitFor();
  await until(async()=>typeof await page.evaluate(()=>JSON.parse(localStorage.getItem('cpr.runId')))==='string');
  result.run_id=await page.evaluate(()=>JSON.parse(localStorage.getItem('cpr.runId')));
  await page.screenshot({path:path.join(out,'real-progress.png')});result.snapshots.push('real-progress.png');
  // Interrupt only browser reads while the original server task continues.
  await page.route('**/api/runs/*/events?*',r=>r.abort('failed'));
  await page.getByLabel('Connection recovery',{exact:true}).waitFor({timeout:25000});
  const activeRun=await get('/api/runs/'+result.run_id);assert.ok(!['failed','cancelled'].includes(activeRun.status));
  await page.unroute('**/api/runs/*/events?*');await page.reload();
  await until(async()=>!await page.getByLabel('Connection recovery',{exact:true}).isVisible());
  assert.equal(await page.evaluate(()=>JSON.parse(localStorage.getItem('cpr.runId'))),result.run_id);
  result.checks.push('Polling interruption and page refresh recover the original in-flight analysis without creating a second run');
  await until(async()=>{
   const run=await get('/api/runs/'+result.run_id);
   if(['failed','cancelled','rejected'].includes(run.status))throw Error('Real analysis failed: '+run.error_code);
   return ['completed','partially_completed'].includes(run.status);
  },900000);
  const run=await get('/api/runs/'+result.run_id),tools=await get('/api/runs/'+result.run_id+'/tools');
  result.status=run.status;result.tools=tools.map(t=>({tool_id:t.request.tool_id,status:t.status,duration_ms:t.duration_ms}));
  assert.equal(result.status,'completed');assert.ok(tools.length>=3);assert.ok(tools.every(t=>t.status==='succeeded'));
  await page.locator('.result-summary').waitFor({timeout:20000});
  assert.ok(await page.getByText('11 of 11 requested categories checked',{exact:true}).isVisible());
  result.checks.push('Real default GPU stages complete successfully and the UI shows the requested coverage');
  await page.evaluate(()=>{document.documentElement.style.scrollBehavior='auto';scrollTo(0,0);});await delay(500);
  await page.screenshot({path:path.join(out,'real-completed.png')});result.snapshots.push('real-completed.png');
  const [file]=await Promise.all([page.waitForEvent('download'),page.getByRole('link',{name:'Export review',exact:true}).click()]);
  assert.ok(file.suggestedFilename().endsWith('.html'));
  const exportPath=path.join(out,'real-review-export.html');await file.saveAs(exportPath);
  const html=fs.readFileSync(exportPath,'utf8');assert.ok(html.includes('<html'));assert.ok(html.length>2000);
  result.consistency=await verifyReview(page,video,result.workspace,run,html);
  result.checks.push('Uploaded file, saved prediction, displayed counts and exported category decisions agree');
  result.export_bytes=Buffer.byteLength(html);result.checks.push('Completed real review exports as a non-empty standalone HTML document');
  await page.getByRole('button',{name:'Make a recap',exact:true}).first().click();
  await until(async()=>{const id=await page.evaluate(()=>JSON.parse(localStorage.getItem('cpr.runId')));return id&&id!==result.run_id;});
  result.recap_run_id=await page.evaluate(()=>JSON.parse(localStorage.getItem('cpr.runId')));
  await until(async()=>['completed','partially_completed'].includes((await get('/api/runs/'+result.recap_run_id)).status));
  assert.equal((await get('/api/runs/'+result.recap_run_id+'/tools')).length,0);
  const history=(await get('/api/sessions/'+result.workspace.session_id+'/history')).items;assert.equal(history.length,2);
  result.checks.push('Recap reuses the completed analysis with zero extra vision calls; practice history contains exactly the analysis and recap');
  // Follow this finding across two assistant turns and into an editable practice note.
  const clipSession = result.workspace.session_id;
  const nextRun = async (oldId, status) => {
    let current;
    await until(async () => {
      const id = await page.evaluate(() => JSON.parse(localStorage.getItem('cpr.runId')));
      if (!id || id === oldId) return false;
      current = await get('/api/runs/'+id);
      assert.equal(current.session_id, clipSession);
      if (['failed','rejected','cancelled'].includes(current.status)) throw Error(current.error_code || current.status);
      return current.status === status;
    });
    return current;
  };
  await page.getByRole('button',{name:'Collapse review assistant'}).click();
  assert.equal(await page.locator('#review-assistant').isVisible(),false);
  await page.getByRole('button',{name:/Flagged for review 1/}).click();
  assert.match(await page.locator('.coverage-selection').innerText(),/Bent arms/i);
  await page.getByRole('button',{name:'Explain Bent arms',exact:true}).click();
  const explained=await nextRun(result.recap_run_id,'completed');
  assert.deepEqual(explained.review_context.target_label_ids,[4]);
  assert.equal((await get('/api/runs/'+explained.id+'/tools')).length,0);
  assert.ok(await page.locator('#review-assistant').isVisible());
  await page.getByRole('textbox',{name:'Your question'}).fill('Can you explain this finding again?');
  await page.getByRole('button',{name:'Send message'}).click();
  const waiting=await nextRun(explained.id,'waiting_user');
  const confirm=page.getByRole('region',{name:'Confirm your review'});
  await confirm.waitFor();
  assert.equal(await confirm.locator('#intent').inputValue(),'explain');
  const sourceCheck=confirm.locator('.source-confirmation input');
  if(await sourceCheck.count()) await sourceCheck.check();
  await confirm.getByRole('button',{name:'Continue review'}).click();
  await until(async()=> (await get('/api/runs/'+waiting.id)).status==='completed');
  const followup=await get('/api/runs/'+waiting.id);
  assert.deepEqual(followup.review_context.target_label_ids,[4]);
  assert.equal(followup.review_context.source_execution_id,explained.review_context.source_execution_id);
  assert.equal((await get('/api/runs/'+waiting.id+'/tools')).length,0);
  await page.getByRole('button',{name:'Draft a practice note'}).click();
  const suggestion=page.locator('#notebook-suggestion');
  await suggestion.waitFor();
  assert.match(await suggestion.innerText(),/Bent arms/i);
  await suggestion.getByRole('button',{name:'Add to my checklist'}).click();
  const notebook=page.getByRole('region',{name:'Personal review notes'});
  const notePath='/api/sessions/'+clipSession+'/notebook';
  const beforeNote=await get(notePath);
  assert.equal(beforeNote.items.length,0);
  await page.route('**'+notePath,route=>route.request().method()==='POST'?route.fulfill({status:503,json:{}}):route.continue());
  await notebook.getByRole('button',{name:'Save notes'}).click();
  await notebook.getByText('Notes could not be saved.',{exact:false}).waitFor();
  assert.equal((await get(notePath)).revision,beforeNote.revision);
  await page.unroute('**'+notePath);
  const saveKeys=[];
  await page.route('**'+notePath,async route=>{
    if(route.request().method()!=='POST') return route.continue();
    saveKeys.push(route.request().headers()['idempotency-key']);
    if(saveKeys.length===1) { await route.fetch(); await route.abort('failed'); }
    else await route.continue();
  });
  await notebook.getByRole('button',{name:'Save notes'}).click();
  await until(()=>saveKeys.length===1);
  await notebook.getByRole('button',{name:'Save notes'}).click();
  await notebook.getByText('Saved for this practice',{exact:true}).waitFor();
  const afterNote=await get(notePath);
  assert.equal(afterNote.revision,beforeNote.revision+1);assert.equal(saveKeys.length,2);assert.equal(saveKeys[0],saveKeys[1]);
  assert.deepEqual(afterNote.items,[{label_id:4,status:'next_focus'}]);
  const pageAtPhone=await ctx.newPage();
  await pageAtPhone.setViewportSize({width:390,height:844});
  await pageAtPhone.goto(base+'/demo/open/D02');
  await pageAtPhone.getByRole('button',{name:'Open review assistant'}).click();
  assert.equal(await pageAtPhone.locator('#review-assistant').isVisible(),true);
  assert.equal(await pageAtPhone.locator('#notebook-suggestion').count(),0);
  await pageAtPhone.keyboard.press('Escape');
  await pageAtPhone.waitForFunction(()=>document.activeElement?.textContent?.includes('Open review assistant'));
  await pageAtPhone.close();
  result.checks.push('Two category-scoped assistant turns used the same source execution with zero CV calls; guided confirmation defaulted to explanation');
  result.checks.push('Confirmed checklist draft and retry after HTTP 503 saved one next-practice item to the original session; mobile reopen and keyboard dismissal passed');

  assert.equal(result.browser_errors.length,0);result.passed=true;result.llm_calls=0;
 }catch(e){result.error=e.stack;await page.screenshot({path:path.join(out,'real-failure.png')});process.exitCode=1;}
 finally{fs.writeFileSync(path.join(out,'real-flow.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result));await browser.close();}
})();
