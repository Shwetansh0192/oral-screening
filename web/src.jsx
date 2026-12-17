import React, { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { ArrowRight, CircleHelp, Cpu, Focus, Image as Picture, ImagePlus, Info, LoaderCircle, LockKeyhole, Scan, ScanLine, ShieldCheck, Sun, Upload, X, RotateCcw } from 'lucide-react'
import '@fontsource-variable/manrope'
import './style.css'

function Header({ready, open}) {
  return <header><div className="wrap row">
    <div className="brand"><svg viewBox="0 0 42 42" width="39" height="39" fill="none" stroke="white" strokeWidth="2.8" strokeLinecap="round"><rect width="42" height="42" rx="13" fill="#008579" stroke="none"/><path d="M10 18v-4q0-4 4-4h4m6 0h4q4 0 4 4v4m0 6v4q0 4-4 4h-4m-6 0h-4q-4 0-4-4v-4"/><circle cx="21" cy="21" r="5.5"/></svg>Ora<span>Lens</span></div>
    <nav><button className="active" onClick={()=>open(null)}><ScanLine/>Screening</button><button onClick={()=>open('Model details')}><Cpu/>Model details</button></nav>
    <div className="row tools"><span className="badge"><i/>{ready ? 'Research mode' : 'Demo mode'}</span><button aria-label="Help" onClick={()=>open('How to use OraLens')}><CircleHelp size={21}/></button></div>
  </div></header>
}

function Guide() {
  return <aside className="card"><div className="art">
    <div className="rings"/><img src="/oral.svg" alt="Illustration of an open mouth"/>
    <svg className="corners" viewBox="0 0 260 150" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round"><path d="M2 21V11Q2 2 11 2H21M239 2H249Q258 2 258 11V21M258 129V139Q258 148 249 148H239M21 148H11Q2 148 2 139V129"/></svg>
  </div><div className="tips"><h2>Image guidelines</h2>
    {[[Sun,'Use even lighting','Avoid glare and harsh shadows.'],[Focus,'Keep the image sharp','Hold the camera steady and in focus.'],[Scan,'Center the area of interest','Keep the full area visible in the frame.']].map(([Icon,title,text])=><div className="tip" key={title}><div className="symbol"><Icon/></div><div><b>{title}</b><p>{text}</p></div></div>)}
  </div></aside>
}

async function sampleFile() {
  const img = new Image()
  img.src = '/oral.svg'
  await img.decode()
  const canvas = document.createElement('canvas')
  canvas.width=800; canvas.height=540
  const ctx = canvas.getContext('2d')
  ctx.fillStyle='#e1f7f4'; ctx.fillRect(0,0,800,540); ctx.drawImage(img,0,0)
  return new File([await new Promise(resolve=>canvas.toBlob(resolve))], 'illustration.png', {type:'image/png'})
}

function Workspace({ready}) {
  const [drag,setDrag]=useState(false), [busy,setBusy]=useState(false), [error,setError]=useState('')
  const [result,setResult]=useState(null), [heat,setHeat]=useState(false)
  const input=useRef()
  async function analyze(file, sample=false) {
    if (busy || (!file && !sample)) return
    setError(''); setBusy(true)
    try {
      if(sample) file=await sampleFile()
      if(file.size>10485760) throw Error('Select an image of 10 MB or less.')
      const body=new FormData(); body.append('file',file)
      const res=await fetch('/api/analyze'+(sample?'?sample=true':''),{method:'POST',body})
      if(!res.ok) throw Error(res.status<500 ? (await res.json()).detail : 'Processing failed. Please try another image.')
      setResult({...await res.json(), sample, fileName:file.name})
    } catch(e) { setError(e.message) } finally { setBusy(false) }
  }
  if (result) return <section className="card upload result" aria-live="polite">
    <div className="row"><h2>{result.sample?'Sample preview':result.score!=null?'Research results':'Image preview'}</h2><button className="link" onClick={()=>{setResult(null);setHeat(false)}}><RotateCcw/>New image</button></div>
    <div className="preview"><img alt={heat?'Grad-CAM overlay':'Selected image'} src={heat?result.heatmap:result.preview}/></div>
    <b className="name">{result.fileName}</b><p>{result.dimensions.join(' × ')} px · {result.brightness}% mean brightness</p>
    {result.score!=null ? <><button className="link" onClick={()=>setHeat(!heat)}>{heat?'View original':'View Grad-CAM'}</button><h3>{result.band} model score · {(result.score*100).toFixed(1)}%</h3><p>B1: {(result.scores.b1*100).toFixed(1)}% · B2: {(result.scores.b2*100).toFixed(1)}%</p><p>{result.recommendation}</p></>:<div className="note"><Info/><p>{result.sample?'This illustration is for testing the upload workflow.':'Trained weights are not installed.'} No cancer risk score was generated.</p></div>}
  </section>
  return <section className="card upload"><div className="row"><h2>Upload image</h2><span className="private"><LockKeyhole/>Private session</span></div>
    <input ref={input} type="file" aria-label="Upload oral image" accept="image/jpeg,image/png" hidden onChange={e=>{analyze(e.target.files[0]);e.target.value=''}}/>
    <div className={'drop '+(drag?'drag':'')} onDragOver={e=>{e.preventDefault();setDrag(true)}} onDragLeave={()=>setDrag(false)} onDrop={e=>{e.preventDefault();setDrag(false);analyze(e.dataTransfer.files[0])}}>
      <div className="papers"><div/><div><ImagePlus size={34} strokeWidth={1.7}/></div></div>
      <h3>{busy?'Processing image…':'Drag & drop your image here'}</h3>
      <p>JPG or PNG · Up to 10 MB</p>
      <button className="primary" disabled={busy} onClick={()=>input.current.click()}>{busy?<LoaderCircle className="spin"/>:<Upload/>}Choose image</button>
    </div>
    {error&&<p className="error" role="alert">{error}</p>}
    <div className="or">or</div>
    <button disabled={busy} className="sample" onClick={()=>analyze(null,true)}><span className="thumb"><Picture/></span>Try a sample image<ArrowRight/></button>
    <p className="privacy"><ShieldCheck/>Images are processed locally and not saved.</p>
  </section>
}

function Modal({name, close, ready}) {
  const ref=useRef()
  useEffect(()=>{ref.current.showModal()},[])
  return <dialog ref={ref} onClose={close}><div className="row"><h2>{name}</h2><button aria-label="Close" onClick={close}><X/></button></div>
    {name==='Model details'?<><h3>{ready?'Two checkpoints loaded':'Demo mode · No weights loaded'}</h3><p>EfficientNet-B1 and B2 process 240 × 240 and 260 × 260 images. The ensemble averages the two positive-class outputs. Grad-CAM highlights areas influencing that class.</p><p>Scores are uncalibrated. The bands at 35% and 65% are illustrative research thresholds, not clinical risk estimates. No clinical validation is included.</p></>:<><h3>1. Choose an image</h3><p>Use a de-identified JPEG or PNG, or try the built-in illustration. Only use images you have permission to process.</p><h3>2. Review the preview</h3><p>Check the dimensions and lighting. Demo mode displays image properties only. Research mode requires both trained checkpoints.</p><h3>3. Start over</h3><p>Select New image to clear your preview. Consult a qualified dental professional about oral health concerns.</p></>}
  </dialog>
}

function App(){
  const [ready,setReady]=useState(false),[modal,setModal]=useState(null)
  useEffect(()=>{fetch('/api/status').then(r=>r.json()).then(s=>setReady(s.models_loaded)).catch(()=>setModal('How to use OraLens'))},[])
  return <><Header ready={ready} open={setModal}/><main className="wrap">
    <h1>Oral cancer screening</h1><p className="intro">{ready?'Upload an oral image for experimental ensemble analysis.':'Upload an oral image to preview the screening workflow.'}</p>
    <div className="layout"><Workspace ready={ready}/><Guide/></div>
    <footer><Info/><p><b>For research use only.</b> OraLens does not provide a medical diagnosis. Consult a qualified healthcare professional for any concerns.</p></footer>
  </main>{modal&&<Modal name={modal} ready={ready} close={()=>setModal(null)}/>}</>
}
createRoot(document.getElementById('root')).render(<App/>)
