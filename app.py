import os, re, json, sqlite3, hashlib
from datetime import datetime, timedelta
import streamlit as st

try:
    import fitz
except ImportError:
    fitz = None
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    TfidfVectorizer = cosine_similarity = None

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(APP_DIR, 'gapfinder.db')
st.set_page_config(page_title='GapFinder AI', page_icon='🎯', layout='wide')

# ---------- Persistence ----------
def db():
    c = sqlite3.connect(DB_PATH)
    c.execute('CREATE TABLE IF NOT EXISTS attempts (id INTEGER PRIMARY KEY, created TEXT, topic TEXT, score INTEGER, total INTEGER, detail TEXT)')
    c.execute('CREATE TABLE IF NOT EXISTS documents (id INTEGER PRIMARY KEY, created TEXT, name TEXT, category TEXT, text_hash TEXT)')
    c.commit(); return c

# ---------- Text ingestion / retrieval ----------
def extract_text(upload):
    data = upload.getvalue()
    if upload.name.lower().endswith('.pdf'):
        if not fitz: return 'PDF parsing unavailable. Install pymupdf.'
        doc = fitz.open(stream=data, filetype='pdf')
        pages = []
        for i, p in enumerate(doc):
            t = p.get_text().strip()
            if t: pages.append(f'[PAGE {i+1}]\n{t}')
        return '\n\n'.join(pages)
    return data.decode('utf-8', errors='ignore')

def chunks(text, size=750, overlap=120):
    clean = re.sub(r'\s+', ' ', text).strip()
    out=[]; start=0
    while start < len(clean):
        end=min(len(clean), start+size)
        out.append(clean[start:end])
        if end == len(clean): break
        start=end-overlap
    return out

def retrieve(query, docs, k=4):
    if not docs: return []
    corpus=[d['text'] for d in docs]
    if TfidfVectorizer:
        try:
            vec=TfidfVectorizer(stop_words='english').fit_transform(corpus+[query])
            scores=cosine_similarity(vec[-1], vec[:-1]).flatten()
            idx=scores.argsort()[::-1][:k]
            return [docs[i] for i in idx if scores[i] > 0]
        except Exception: pass
    terms=set(re.findall(r'\w+', query.lower()))
    scored=[]
    for d in docs:
        score=len(terms & set(re.findall(r'\w+',d['text'].lower())))
        scored.append((score,d))
    return [d for s,d in sorted(scored, reverse=True)[:k] if s>0]

# ---------- Optional Gemini generation ----------
def gemini(prompt, context=''):
    key=os.getenv('GEMINI_API_KEY') or st.session_state.get('api_key','')
    if not key: return None
    try:
        from google import genai
        client=genai.Client(api_key=key)
        response=client.models.generate_content(model='gemini-2.5-flash', contents=f"Use ONLY this source context. If it does not contain the answer, say so.\nSOURCE CONTEXT:\n{context}\n\nTASK:\n{prompt}")
        return response.text
    except Exception as e:
        return f'AI request failed: {e}'

# ---------- UI helpers ----------
def source_context(found):
    return '\n\n'.join(f"[Source: {d['name']} | {d['category']} | {d['page']} ]\n{d['text']}" for d in found)

def guess_topic(text):
    # Lightweight topic guess from most frequent non-trivial terms
    words=re.findall(r'[A-Za-z][A-Za-z\-]{3,}',text.lower())
    stop=set('this that with from have were what when where which their about into than then them they your these those also each more most some such using used use can will would should could because while between after before'.split())
    counts={}
    for w in words:
        if w not in stop: counts[w]=counts.get(w,0)+1
    if not counts: return 'General concepts'
    return ' '.join(w.title() for w,_ in sorted(counts.items(),key=lambda x:x[1],reverse=True)[:2])

def build_topics(docs):
    topics={}
    for d in docs:
        topic=d.get('topic') or guess_topic(d['text'])
        topics.setdefault(topic,[]).append(d)
    return topics

def generated_quiz(docs, n=8):
    # Reliable offline starter questions using source chunks; Gemini improves variety when configured.
    items=[]
    for d in docs:
        sentences=re.split(r'(?<=[.!?])\s+',d['text'])
        for s in sentences:
            s=s.strip()
            if 45<=len(s)<=220 and len(re.findall(r'\w+',s))>=8:
                items.append((s,d))
    seen=set(); q=[]
    for s,d in items:
        if s in seen: continue
        seen.add(s)
        words=re.findall(r'\b[A-Za-z]{4,}\b',s)
        target=next((w for w in words if w.lower() not in {'this','that','with','from','which','there','their','these','those','because','about','would','could','should'}), None)
        if not target: continue
        masked=re.sub(r'\b'+re.escape(target)+r'\b','________',s, count=1, flags=re.I)
        options=[target]
        for w in words:
            if w.lower()!=target.lower() and w not in options and len(options)<4: options.append(w)
        while len(options)<4: options.append('None of these')
        # shuffle deterministic by sentence hash
        options=sorted(options, key=lambda x: hashlib.md5((s+x).encode()).hexdigest())
        q.append({'question':f'Fill in the blank based on your material: {masked}', 'options':options,'answer':target,'explanation':s,'source':d})
        if len(q)>=n: break
    return q

# ---------- Session setup ----------
for key,default in [('docs',[]),('quiz',[]),('quiz_answers',{}),('quiz_submitted',False),('gap',{}),('revision_plan',[]),('login',False),('user','Student')]:
    if key not in st.session_state: st.session_state[key]=default

# ---------- Sidebar ----------
with st.sidebar:
    st.title('🎯 GapFinder AI')
    st.caption('Diagnostic Study Assistant')
    st.divider()
    st.subheader('Demo Login')
    if not st.session_state.login:
        email=st.text_input('Email',value='student@demo.com')
        password=st.text_input('Password',value='demo123',type='password')
        if st.button('Login',use_container_width=True):
            if email=='student@demo.com' and password=='demo123':
                st.session_state.login=True; st.session_state.user='Demo Student'; st.rerun()
            else: st.error('Use student@demo.com / demo123')
    else:
        st.success('Logged in as Demo Student')
        if st.button('Logout'): st.session_state.login=False; st.rerun()
    st.divider()
    st.subheader('AI Configuration')
    st.session_state.api_key=st.text_input('Gemini API key (optional)',type='password',help='Without a key, retrieval and offline quiz features still work.')
    st.caption('🔒 Files are processed locally in this prototype. Gemini is used only if you enter a key.')
    nav=st.radio('Navigate',['Dashboard','Upload Materials','Diagnostic Quiz','Gap Report','Revision Plan','Grounded Tutor'],label_visibility='collapsed')

# ---------- Access ----------
if not st.session_state.login:
    st.title('Welcome to GapFinder AI')
    st.markdown('### Find what you don’t know—before exam day.')
    st.info('Demo credentials: **student@demo.com** / **demo123**')
    st.markdown('Upload your syllabus and study materials, take a diagnostic, discover weak topics, and get a focused revision plan.')
    st.stop()


# ---------- Pages ----------
if nav=='Dashboard':
    st.title('📊 Student Dashboard')
    st.caption('Your preparation, diagnosed and improved.')
    total=len(st.session_state.docs)
    attempts=0; avg=0; latest=[]
    c=db(); rows=c.execute('SELECT topic,score,total,created FROM attempts ORDER BY id DESC').fetchall(); c.close()
    if rows:
        attempts=len(rows); avg=round(sum(r[1]/max(1,r[2])*100 for r in rows)/len(rows))
    a,b,d=st.columns(3)
    a.metric('Materials Uploaded',total); b.metric('Quiz Attempts',attempts); d.metric('Average Score',f'{avg}%')
    st.markdown('### Your learning workflow')
    st.markdown('**1. Upload** → **2. Take diagnostic** → **3. Discover gaps** → **4. Revise** → **5. Re-test**')
    st.markdown('### Quick start')
    if not total: st.warning('Start by uploading a syllabus, textbook PDF, notes, or past paper from **Upload Materials**.')
    else: st.success(f'{total} source file(s) loaded. Take your diagnostic quiz to identify knowledge gaps.')
    if rows:
        st.markdown('### Recent attempts')
        st.dataframe([{'Topic':r[0],'Score':f'{r[1]}/{r[2]}','Date':r[3]} for r in rows[:10]],use_container_width=True)
    st.markdown('### Diagnosis overview')
    if st.session_state.gap:
        for topic,info in st.session_state.gap.items():
            st.write(f"**{topic}** — {info['tier']} · {info['score']}%")
    else: st.caption('Your gap report will appear here after your first quiz.')

elif nav=='Upload Materials':
    st.title('📚 Upload Study Materials')
    st.write('Upload syllabus, study notes, textbook chapters, or past question papers. PDFs and TXT files are supported.')
    uploads=st.file_uploader('Choose files',type=['pdf','txt'],accept_multiple_files=True)
    category=st.selectbox('Material category',['Syllabus','Study Material','Past Papers'])
    if st.button('Process uploaded materials',type='primary',disabled=not uploads):
        newdocs=[]
        for f in uploads:
            txt=extract_text(f)
            if not txt.strip(): st.warning(f'No text extracted from {f.name}'); continue
            for i,ch in enumerate(chunks(txt)):
                page_match=re.search(r'\[PAGE (\d+)\]',ch)
                newdocs.append({'name':f.name,'category':category,'page':page_match.group(1) if page_match else 'N/A','text':ch,'topic':guess_topic(ch),'chunk':i})
            c=db(); c.execute('INSERT INTO documents(created,name,category,text_hash) VALUES(?,?,?,?)',(datetime.now().isoformat(),f.name,category,hashlib.sha256(txt.encode()).hexdigest())); c.commit(); c.close()
        st.session_state.docs.extend(newdocs)
        st.success(f'Processed {len(uploads)} file(s), extracted {len(newdocs)} searchable chunks.')
    if st.session_state.docs:
        st.markdown('### Indexed source chunks')
        st.dataframe([{'File':d['name'],'Category':d['category'],'Page':d['page'],'Topic guess':d['topic'],'Characters':len(d['text'])} for d in st.session_state.docs],use_container_width=True)
        if st.button('Clear materials'): st.session_state.docs=[]; st.session_state.quiz=[]; st.session_state.gap={}; st.rerun()

elif nav=='Diagnostic Quiz':
    st.title('📝 Diagnostic Assessment')
    st.write('Questions are derived from the text you uploaded. Each question is linked to a source chunk.')
    if not st.session_state.docs: st.warning('Upload materials first.'); st.stop()
    if st.button('Generate diagnostic quiz',type='primary'):
        st.session_state.quiz=generated_quiz(st.session_state.docs,10); st.session_state.quiz_answers={}; st.session_state.quiz_submitted=False
        if st.session_state.api_key:
            st.info('Source-grounded question set prepared. AI key is configured for tutor explanations.')
    if st.session_state.quiz:
        with st.form('quiz_form'):
            for i,q in enumerate(st.session_state.quiz):
                st.markdown(f'**Q{i+1}. {q["question"]}**')
                st.caption(f"Source: {q['source']['name']} · Page {q['source']['page']}")
                st.session_state.quiz_answers[i]=st.radio('Choose one',q['options'],key=f'q{i}',label_visibility='collapsed')
            submit=st.form_submit_button('Submit diagnostic')
        if submit:
            st.session_state.quiz_submitted=True
            score=sum(1 for i,q in enumerate(st.session_state.quiz) if st.session_state.quiz_answers.get(i)==q['answer'])
            st.session_state.last_score=score; st.session_state.last_total=len(st.session_state.quiz)
            topics={}
            for i,q in enumerate(st.session_state.quiz):
                topic=q['source']['topic']; topics.setdefault(topic,{'correct':0,'total':0,'mistakes':[]})
                topics[topic]['total']+=1
                if st.session_state.quiz_answers.get(i)==q['answer']: topics[topic]['correct']+=1
                else: topics[topic]['mistakes'].append(q['explanation'])
            gap={}
            for topic,v in topics.items():
                pct=round(v['correct']/v['total']*100)
                tier='Weak' if pct<50 else ('Medium' if pct<75 else 'Strong')
                gap[topic]={'score':pct,'tier':tier,'correct':v['correct'],'total':v['total'],'reasons':v['mistakes'][:3]}
            st.session_state.gap=gap
            c=db(); c.execute('INSERT INTO attempts(created,topic,score,total,detail) VALUES(?,?,?,?,?)',(datetime.now().isoformat(),'Overall',score,len(st.session_state.quiz),json.dumps(gap))); c.commit(); c.close()
            st.success(f'Diagnostic submitted: {score}/{len(st.session_state.quiz)} ({round(score/len(st.session_state.quiz)*100)}%)')
            for i,q in enumerate(st.session_state.quiz):
                ok=st.session_state.quiz_answers.get(i)==q['answer']
                with st.expander(f'Q{i+1} · {"Correct" if ok else "Review"}'):
                    st.write('**Correct answer:**',q['answer']); st.write('**Explanation/source text:**',q['explanation']); st.caption(f"Source: {q['source']['name']} · Page {q['source']['page']}")

elif nav=='Gap Report':
    st.title('🎯 Knowledge Gap Report')
    st.caption('Your diagnosis is based on quiz performance, not assumptions.')
    if not st.session_state.gap: st.info('Complete a diagnostic quiz to generate your gap report.'); st.stop()
    for tier,emoji in [('Weak','🔴'),('Medium','🟡'),('Strong','🟢')]:
        st.subheader(f'{emoji} {tier}')
        found=[(t,v) for t,v in st.session_state.gap.items() if v['tier']==tier]
        if not found: st.caption('No topics in this tier yet.')
        for topic,v in found:
            with st.container(border=True):
                st.markdown(f'### {topic} · {v["score"]}%')
                st.progress(v['score']/100)
                st.caption(f"{v['correct']} correct out of {v['total']}")
                if v['reasons']: st.write('**Why this needs attention:**',v['reasons'][0])
                else: st.write('**Evidence:** All questions for this topic were answered correctly.')

elif nav=='Revision Plan':
    st.title('🗓️ Adaptive Revision Plan')
    if not st.session_state.gap: st.warning('Take a diagnostic quiz first.'); st.stop()
    days=st.slider('Days until exam',1,30,5); hours=st.slider('Hours available per day',1,8,2)
    topics=sorted(st.session_state.gap.items(),key=lambda x:(x[1]['score'], x[1]['tier']=='Strong'))
    weak=[(t,v) for t,v in topics if v['tier']!='Strong']; strong=[(t,v) for t,v in topics if v['tier']=='Strong']
    daily_minutes=hours*60; slots=[]
    order=weak+strong
    for day in range(1,days+1):
        topic,v=order[(day-1)%max(1,len(order))] if order else ('Review uploaded material',{})
        mins=daily_minutes
        if v.get('tier')=='Weak': activity='Concept review + worked examples + 10 practice questions'
        elif v.get('tier')=='Medium': activity='Focused revision + 8 practice questions'
        else: activity='Quick recap + mixed practice'
        slots.append({'Day':day,'Focus':topic,'Time':f'{mins} min','Activity':activity,'Current score':f"{v.get('score','—')}%"})
    st.dataframe(slots,use_container_width=True,hide_index=True)
    st.markdown('### Priority logic')
    st.write('Weakest topics are scheduled first. Medium topics follow, with Strong topics receiving lighter review. Re-run the diagnostic after studying to refresh the plan.')

elif nav=='Grounded Tutor':
    st.title('💬 Grounded Tutor')
    st.caption('Answers are based only on retrieved chunks from your uploaded materials.')
    if not st.session_state.docs: st.warning('Upload materials first.'); st.stop()
    question=st.text_input('What topic do you want explained?')
    if st.button('Explain from my materials',type='primary',disabled=not question):
        found=retrieve(question,st.session_state.docs,4)
        if not found: st.warning('I could not find relevant information in your uploaded materials.')
        else:
            ctx=source_context(found)
            answer=gemini(question,ctx)
            if answer: st.markdown(answer)
            else: st.info('Gemini API key not configured. Retrieved source excerpts are shown below so you can still study.')
            st.markdown('### Retrieved sources')
            for d in found:
                with st.expander(f"{d['name']} · Page {d['page']} · {d['topic']}"):
                    st.write(d['text'])
    st.divider()
    st.caption('Retrieval is performed locally using TF-IDF similarity. Generation uses Gemini only when an API key is supplied.')

st.sidebar.caption('GapFinder AI · Prototype build')
