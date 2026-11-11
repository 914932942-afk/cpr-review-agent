// New upload -> real GPU analysis -> refresh recovery -> recap -> HTML export.
// Uses a new practice; does not consume D03 or modify any algorithm profile.
const fs=require('fs');
const path=require('path');
const assert=require('assert/strict');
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
  await page.getByLabel('Upload practice video',{exact:true}).setInputFiles(path.join(root,'workspaces/m5-cascade-v1/data/public_cpr/rgb-acceptance-v1/records/SupC04--r00--ch0/video.mp4'));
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
  result.export_bytes=Buffer.byteLength(html);result.checks.push('Completed real review exports as a non-empty standalone HTML document');
  await page.getByRole('button',{name:'Make a recap',exact:true}).first().click();
  await until(async()=>{const id=await page.evaluate(()=>JSON.parse(localStorage.getItem('cpr.runId')));return id&&id!==result.run_id;});
  result.recap_run_id=await page.evaluate(()=>JSON.parse(localStorage.getItem('cpr.runId')));
  await until(async()=>['completed','partially_completed'].includes((await get('/api/runs/'+result.recap_run_id)).status));
  assert.equal((await get('/api/runs/'+result.recap_run_id+'/tools')).length,0);
  const history=(await get('/api/sessions/'+result.workspace.session_id+'/history')).items;assert.equal(history.length,2);
  result.checks.push('Recap reuses the completed analysis with zero extra vision calls; practice history contains exactly the analysis and recap');
  assert.equal(result.browser_errors.length,0);result.passed=true;result.llm_calls=0;
 }catch(e){result.error=e.stack;await page.screenshot({path:path.join(out,'real-failure.png')});process.exitCode=1;}
 finally{fs.writeFileSync(path.join(out,'real-flow.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result));await browser.close();}
})();
