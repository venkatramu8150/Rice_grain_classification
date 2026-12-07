document.addEventListener('DOMContentLoaded', () => {
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const previewContainer = document.getElementById('preview-container');
    const imagePreview = document.getElementById('image-preview');
    const clearBtn = document.getElementById('clear-btn');
    const predictBtn = document.getElementById('predict-btn');
    const loadingState = document.getElementById('loading-state');
    const resultSection = document.getElementById('result-section');

    const resVariety = document.getElementById('res-variety');
    const resConfidence = document.getElementById('res-confidence');
    const confidenceBar = document.getElementById('confidence-bar');
    const qualityGrade = document.getElementById('quality-grade');
    const qualityScore = document.getElementById('quality-score');
    const qualityBar = document.getElementById('quality-bar');
    const qualityAdvice = document.getElementById('quality-advice');
    const dishesList = document.getElementById('dishes-list');
    const resetBtn = document.getElementById('reset-btn');

    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    let currentFile = null;

    // ---------- Upload & drag-drop ----------
    dropZone.addEventListener('click', () => fileInput.click());
    dropZone.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); }
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) handleFile(e.target.files[0]);
    });

    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(ev =>
        dropZone.addEventListener(ev, (e) => { e.preventDefault(); e.stopPropagation(); }));
    ['dragenter', 'dragover'].forEach(ev =>
        dropZone.addEventListener(ev, () => dropZone.classList.add('dragover')));
    ['dragleave', 'drop'].forEach(ev =>
        dropZone.addEventListener(ev, () => dropZone.classList.remove('dragover')));
    dropZone.addEventListener('drop', (e) => {
        if (e.dataTransfer.files.length > 0) handleFile(e.dataTransfer.files[0]);
    });

    function handleFile(file) {
        const valid = ['image/jpeg', 'image/jpg', 'image/png'];
        if (!valid.includes(file.type)) {
            alert('Please choose a JPG, JPEG, or PNG image.');
            return;
        }
        currentFile = file;
        const reader = new FileReader();
        reader.onload = () => {
            imagePreview.src = reader.result;
            dropZone.classList.add('hidden');
            previewContainer.classList.remove('hidden');
            resultSection.classList.add('hidden');
        };
        reader.readAsDataURL(file);
    }

    clearBtn.addEventListener('click', () => {
        currentFile = null;
        fileInput.value = '';
        imagePreview.src = '';
        previewContainer.classList.add('hidden');
        resultSection.classList.add('hidden');
        dropZone.classList.remove('hidden');
    });

    resetBtn.addEventListener('click', () => clearBtn.click());

    // ---------- Request ----------
    predictBtn.addEventListener('click', async () => {
        if (!currentFile) return;
        predictBtn.disabled = true;
        loadingState.classList.remove('hidden');
        resultSection.classList.add('hidden');
        confidenceBar.style.width = '0%';
        qualityBar.style.width = '0%';

        const formData = new FormData();
        formData.append('file', currentFile);

        try {
            const response = await fetch('/predict', { method: 'POST', body: formData });
            const data = await response.json();
            if (!response.ok) throw new Error(data.error || 'Classification failed. Try another image.');
            displayResult(data);
        } catch (err) {
            console.error(err);
            alert(err.message);
        } finally {
            predictBtn.disabled = false;
            loadingState.classList.add('hidden');
        }
    });

    // ---------- Render ----------
    function displayResult(data) {
        // Variety
        resVariety.textContent = data.class;

        // Confidence
        animateValue(resConfidence, 0, data.confidence, 1000);
        setBar(confidenceBar, data.confidence);

        // Quality
        const q = data.quality || {};
        qualityGrade.textContent = q.grade || '—';
        animateValue(qualityScore, 0, q.confidence || 0, 1000);
        setBar(qualityBar, q.confidence || 0);

        qualityAdvice.textContent = q.advice || '';

        // Preparations
        dishesList.innerHTML = '';
        (data.dishes || []).forEach(dish => {
            const li = document.createElement('li');
            const name = document.createElement('div');
            name.className = 'dish-name';
            name.textContent = dish.name;
            const note = document.createElement('div');
            note.className = 'dish-note';
            note.textContent = dish.note || '';
            const cell = document.createElement('div');
            cell.appendChild(name);
            cell.appendChild(note);
            li.appendChild(cell);
            dishesList.appendChild(li);
        });

        resultSection.classList.remove('hidden');
        resultSection.scrollIntoView({ behavior: reduceMotion ? 'auto' : 'smooth', block: 'start' });
    }

    function setBar(el, pct) {
        if (reduceMotion) { el.style.width = pct + '%'; return; }
        requestAnimationFrame(() => { el.style.width = pct + '%'; });
    }

    function animateValue(el, start, end, duration) {
        if (reduceMotion) { el.textContent = Number(end).toFixed(1) + '%'; return; }
        let t0 = null;
        const step = (t) => {
            if (!t0) t0 = t;
            const p = Math.min((t - t0) / duration, 1);
            const eased = 1 - Math.pow(1 - p, 4);
            el.textContent = (start + eased * (end - start)).toFixed(1) + '%';
            if (p < 1) requestAnimationFrame(step);
        };
        requestAnimationFrame(step);
    }
});
