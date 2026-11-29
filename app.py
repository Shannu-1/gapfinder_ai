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

# ---------- Persistence / accounts ----------
def db():
    c = sqlite3.connect(DB_PATH)
    c.execute('CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, email TEXT NOT NULL UNIQUE, password_hash TEXT NOT NULL, created TEXT)')
    c.execute('CREATE TABLE IF NOT EXISTS attempts (id INTEGER PRIMARY KEY, user_id INTEGER, created TEXT, topic TEXT, score INTEGER, total INTEGER, detail TEXT)')
    c.execute('CREATE TABLE IF NOT EXISTS documents (id INTEGER PRIMARY KEY, user_id INTEGER, created TEXT, name TEXT, category TEXT, text_hash TEXT)')
    c.execute('CREATE TABLE IF NOT EXISTS document_chunks (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER, document_id INTEGER, name TEXT, category TEXT, page TEXT, text TEXT, topic TEXT, chunk INTEGER)')
    # Migrate older demo DBs if columns were created before account support.
    for table, column, definition in [('attempts','user_id','INTEGER'), ('documents','user_id','INTEGER')]:
        existing=[row[1] for row in c.execute(f'PRAGMA table_info({table})').fetchall()]
        if column not in existing:
            c.execute(f'ALTER TABLE {table} ADD COLUMN {column} {definition}')
    c.commit(); return c

def password_hash(password):
    salt=os.urandom(16).hex()
    digest=hashlib.pbkdf2_hmac('sha256',password.encode('utf-8'),bytes.fromhex(salt),200000).hex()
    return f'{salt}:{digest}'

def password_matches(password, stored):
    try:
        salt, expected=stored.split(':',1)
        actual=hashlib.pbkdf2_hmac('sha256',password.encode('utf-8'),bytes.fromhex(salt),200000).hex()
        return hashlib.compare_digest(actual,expected)
    except Exception:
        return False

def load_user_gap(user_id):
    c=db(); row=c.execute('SELECT detail FROM attempts WHERE user_id=? ORDER BY id DESC LIMIT 1',(user_id,)).fetchone(); c.close()
    try: return json.loads(row[0]) if row and row[0] else {}
    except Exception: return {}

def load_user_docs(user_id):
    c=db(); rows=c.execute('SELECT name,category,page,text,topic,chunk FROM document_chunks WHERE user_id=? ORDER BY id',(user_id,)).fetchall(); c.close()
    return [{'name':r[0],'category':r[1],'page':r[2],'text':r[3],'topic':r[4],'chunk':r[5]} for r in rows]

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
for key,default in [('docs',[]),('quiz',[]),('quiz_answers',{}),('quiz_submitted',False),('gap',{}),('revision_plan',[]),('login',False),('user',''),('user_id',None)]:
    if key not in st.session_state: st.session_state[key]=default

# ---------- Sidebar / Authentication ----------
with st.sidebar:
    st.title('🎯 GapFinder AI')
    st.caption('Diagnostic Study Assistant')
    st.divider()
    if st.session_state.login:
        st.success(f"Logged in: {st.session_state.user}")
        if st.button('Logout', use_container_width=True):
            for key in ['docs','quiz','quiz_answers','quiz_submitted','gap','revision_plan','login','user','user_id']:
                st.session_state.pop(key, None)
            st.rerun()
    st.divider()
    st.subheader('AI Configuration')
    st.session_state.api_key=st.text_input('Gemini API key (optional)',type='password',help='Without a key, retrieval and offline quiz features still work.')
    st.caption('🔒 Documents are processed locally in this prototype. Gemini is used only if you enter a key.')
    nav=st.radio('Navigate',['Dashboard','Upload Materials','Diagnostic Quiz','Gap Report','Revision Plan','Grounded Tutor'],label_visibility='collapsed')

if not st.session_state.login:
    st.title('Welcome to GapFinder AI')
    st.markdown('### Find what you don’t know—before exam day.')
    login_tab, signup_tab = st.tabs(['Login', 'Create account'])
    with login_tab:
        login_email=st.text_input('Email',key='login_email')
        login_password=st.text_input('Password',type='password',key='login_password')
        if st.button('Login',type='primary',key='login_button'):
            c=db(); row=c.execute('SELECT id,name,password_hash FROM users WHERE email=?',(login_email.strip().lower(),)).fetchone(); c.close()
            if row and password_matches(login_password,row[2]):
                st.session_state.login=True; st.session_state.user=row[1]; st.session_state.user_id=row[0]
                for key,default in [('docs',load_user_docs(row[0])),('quiz',[]),('quiz_answers',{}),('quiz_submitted',False),('gap',load_user_gap(row[0])),('revision_plan',[])]: st.session_state[key]=default
                st.rerun()
            else: st.error('Incorrect email or password. If you are new, create an account.')
    with signup_tab:
        signup_name=st.text_input('Full name',key='signup_name')
        signup_email=st.text_input('Email address',key='signup_email')
        signup_password=st.text_input('Password (minimum 6 characters)',type='password',key='signup_password')
        signup_confirm=st.text_input('Confirm password',type='password',key='signup_confirm')
        if st.button('Create account',type='primary',key='signup_button'):
            name=signup_name.strip(); email=signup_email.strip().lower(); pw=signup_password
            if not name or not email or not pw: st.error('Please fill all fields.')
            elif len(pw)<6: st.error('Password must be at least 6 characters.')
            elif pw!=signup_confirm: st.error('Passwords do not match.')
            else:
                try:
                    c=db(); c.execute('INSERT INTO users(name,email,password_hash,created) VALUES(?,?,?,?)',(name,email,password_hash(pw),datetime.now().isoformat())); c.commit()
                    row=c.execute('SELECT id FROM users WHERE email=?',(email,)).fetchone(); c.close()
                    st.session_state.login=True; st.session_state.user=name; st.session_state.user_id=row[0]
                    for key,default in [('docs',[]),('quiz',[]),('quiz_answers',{}),('quiz_submitted',False),('gap',{}),('revision_plan',[])]: st.session_state[key]=default
                    st.success('Account created!'); st.rerun()
                except sqlite3.IntegrityError: st.error('This email is already registered. Try logging in.')
    st.info('Create a personal account to keep your study session separate from other students.')
    st.stop()

# ---------- Access ----------
if not st.session_state.login:
    st.stop()

# ---------- Pages ----------
if nav=='Dashboard':
    st.title('📊 Student Dashboard')
    st.caption('Your preparation, diagnosed and improved.')
    total=len(st.session_state.docs)
    attempts=0; avg=0; latest=[]
    c=db(); rows=c.execute('SELECT topic,score,total,created FROM attempts WHERE user_id=? ORDER BY id DESC',(st.session_state.user_id,)).fetchall(); c.close()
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
            c=db(); c.execute('INSERT INTO documents(user_id,created,name,category,text_hash) VALUES(?,?,?,?,?)',(st.session_state.user_id,datetime.now().isoformat(),f.name,category,hashlib.sha256(txt.encode()).hexdigest())); document_id=c.execute('SELECT last_insert_rowid()').fetchone()[0]
            for i,ch in enumerate(chunks(txt)):
                page_match=re.search(r'\[PAGE (\d+)\]',ch)
                doc_chunk={'name':f.name,'category':category,'page':page_match.group(1) if page_match else 'N/A','text':ch,'topic':guess_topic(ch),'chunk':i}
                newdocs.append(doc_chunk)
                c.execute('INSERT INTO document_chunks(user_id,document_id,name,category,page,text,topic,chunk) VALUES(?,?,?,?,?,?,?,?)',(st.session_state.user_id,document_id,doc_chunk['name'],doc_chunk['category'],doc_chunk['page'],doc_chunk['text'],doc_chunk['topic'],doc_chunk['chunk']))
            c.commit(); c.close()
        st.session_state.docs.extend(newdocs)
        st.success(f'Processed {len(uploads)} file(s), extracted {len(newdocs)} searchable chunks.')
    if st.session_state.docs:
        st.markdown('### Indexed source chunks')
        st.dataframe([{'File':d['name'],'Category':d['category'],'Page':d['page'],'Topic guess':d['topic'],'Characters':len(d['text'])} for d in st.session_state.docs],use_container_width=True)
        if st.button('Clear materials'):
            st.session_state.docs=[]; st.session_state.quiz=[]; st.session_state.gap={}
            c=db(); c.execute('DELETE FROM document_chunks WHERE user_id=?',(st.session_state.user_id,)); c.execute('DELETE FROM documents WHERE user_id=?',(st.session_state.user_id,)); c.commit(); c.close(); st.rerun()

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
            c=db(); c.execute('INSERT INTO attempts(user_id,created,topic,score,total,detail) VALUES(?,?,?,?,?,?)',(st.session_state.user_id,datetime.now().isoformat(),'Overall',score,len(st.session_state.quiz),json.dumps(gap))); c.commit(); c.close()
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
