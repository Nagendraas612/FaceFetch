<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f2027,50:203a43,100:2c5364&height=170&section=header&text=FaceFetch&fontSize=54&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Find%20every%20photo%20of%20you%20in%20a%20massive%20event%20album&descAlignY=60&descSize=15" width="100%" alt="FaceFetch"/>

[![Live demo](https://img.shields.io/badge/Live%20demo-facefetch--ai.onrender.com-46E3B7?style=for-the-badge&logo=render&logoColor=black)](https://facefetch-ai.onrender.com/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![MongoDB](https://img.shields.io/badge/MongoDB-47A248?style=for-the-badge&logo=mongodb&logoColor=white)](https://www.mongodb.com/)

</div>

FaceFetch is a modern, high-performance web application designed to automatically scan massive event albums and find every photo containing your face. Simply upload a few selfies to create your **Face DNA**, point the app to a Google Drive folder or upload local photos, and let the AI find you instantly!

> **Live demo:** [facefetch-ai.onrender.com](https://facefetch-ai.onrender.com/) — free tier, so the first load may take ~a minute to wake up.

## ✨ Features

- 🧬 **Biometric Face DNA:** Upload 3-5 selfies to create a highly accurate reference matrix of your face, encrypted at rest (Fernet) before storage.
- ⚡ **Hybrid Scan Architecture:** Leverages client-side AI (`face-api.js`) for lightning-fast pre-filtering (skips photos with no faces instantly) and server-side matching (`dlib/face_recognition`) for maximum accuracy.
- 📂 **Google Drive Integration:** Seamlessly scan public Google Drive event folders without downloading the entire album to your device.
- 🚀 **Built for Scale:** Optimized to run efficiently on low-memory environments (like Render's Free Tier) by keeping image batches small and using the optimized HOG detection model.
- 🔒 **Privacy First:** Face encodings and Google refresh tokens are encrypted (Fernet) before storage in MongoDB, and photos from Google Drive are proxied safely.
- 📦 **One-Click ZIP Download:** Easily download a curated ZIP file containing only the photos where you appear!

---

## 🛠 Tech Stack

- **Frontend:** Vanilla JS, HTML5, CSS3, `face-api.js` (Client-side AI), JSZip
- **Backend:** Python 3.12, FastAPI, Uvicorn
- **AI/ML:** `dlib`, `face_recognition`, NumPy, OpenCV, Pillow
- **Database:** MongoDB (Motor Async)
- **Auth:** Google OAuth 2.0

---

<details>
<summary><b>🚀 Quick start — run it locally</b></summary>

<br/>

## 🚀 Quick Start (Local Development)

### 1. Prerequisites
- Python 3.12+
- CMake & C++ Build Tools (Required to compile `dlib`)
- MongoDB cluster (Atlas or local)
- Google Cloud Console Project (for OAuth Client ID & Secret)

### 2. Installation

Clone the repository:
```bash
git clone https://github.com/Nagendraas612/FaceFetch.git
cd FaceFetch
```

Create a virtual environment and install dependencies:
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Environment Variables
Create a `.env` file in the root directory (do not commit it!) and add your credentials:
```env
MONGO_URI=
GOOGLE_CLIENT_ID=
GOOGLE_CLIENT_SECRET=
GOOGLE_API_KEY=
SESSION_SECRET=
ENCRYPTION_KEY=
ENVIRONMENT=development
ALLOWED_ORIGINS=http://localhost:8000
TRUSTED_HOSTS=
ALLOW_DEV_BYPASS=false
```

Generate `SESSION_SECRET` with `python -c "import secrets; print(secrets.token_hex(32))"` and
`ENCRYPTION_KEY` with `python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"`.
In production both are required, `ALLOWED_ORIGINS` must list your real origin(s)
(not `*`), and losing `ENCRYPTION_KEY` makes stored Face DNA unreadable — back it up
outside the repo. See `.env.example`.

### 4. Run the Server
Start the FastAPI server using Uvicorn:
```bash
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```
The app will be available at: `http://localhost:8000`

</details>

---

## ⚙️ How It Works (The Hybrid Pipeline)

1. **Pre-Filtering:** The client browser fetches image data and runs an SSD MobileNet model (`face-api.js`) to ensure at least one human face exists in the photo.
2. **Batching:** Valid photos are grouped into micro-batches and sent to the server.
3. **Enhancement:** The server applies CLAHE (Contrast Limited Adaptive Histogram Equalization) to improve detection in poor lighting.
4. **Encoding & Matching:** The `dlib` HOG model detects bounding boxes, extracts the 128-d face encodings, and compares them against the user's saved Face DNA using a strict distance threshold.
5. **Results:** Matched photos are immediately pushed back to the client interface for live preview and downloading.

---

## ⚠️ Notes on Free Tier Hosting (e.g., Render)

FaceFetch is heavily optimized to run on 512MB RAM environments. The **CNN model** option has been intentionally disabled in the UI for free-tier deployments as deep-learning facial recognition requires significantly more RAM and a dedicated GPU to prevent Out-Of-Memory (OOM) crashes. The optimized **HOG model** provides an excellent balance of speed and accuracy!

---

## 🏗 Architecture

```mermaid
flowchart LR
    A[Browser: face-api.js pre-filter] -->|only photos with faces| B[FastAPI server]
    B --> C[dlib HOG detection + 128-d encodings]
    C --> D[Ensemble matching vs Face DNA]
    B <--> E[(MongoDB: encrypted Face DNA + tokens)]
    B <--> F[Google Drive API]
    D --> G[Live gallery + ZIP download]
```

## 🧪 Tests

```bash
pip install pytest httpx fastapi uvicorn python-multipart motor pymongo python-dotenv authlib itsdangerous requests Pillow numpy cryptography
python -m pytest tests/ -q
```

Tests mock `face_recognition`, so they run fast without dlib models. CI runs them on every push.

## 📚 What I Learned

- **Free-tier memory is a design constraint:** Render's 512MB limit forced HOG over CNN, 1024px scan caps, tiny batches, and a pure-NumPy DBSCAN instead of scikit-learn.
- **Hybrid edge-cloud beats pure cloud:** filtering faceless photos in the browser saves most server work on big albums.
- **Biometric data needs real protection:** face encodings and OAuth tokens are encrypted at rest, with migration for older records.

## 📄 License
This project is for personal use and portfolio demonstration.

---

<details>
<summary><b>🔧 Troubleshooting</b></summary>

<br/>

## 🔧 Troubleshooting

### "No supported images found in the Drive folder"

This error can occur for several reasons:

#### 1. **Google API Key Not Configured**

If you're trying to scan a **public** Google Drive folder without logging in, you need a Google API Key:

1. Go to [Google Cloud Console](https://console.cloud.google.com/apis/credentials)
2. Create a new API Key
3. Enable the **Google Drive API** for your project: https://console.cloud.google.com/apis/library/drive.googleapis.com
4. Add the key to your `.env` file:
   ```env
   GOOGLE_API_KEY=your_actual_api_key_here
   ```

#### 2. **Folder is Private**

If the Google Drive folder requires authentication:
- Option A: Make the folder publicly accessible (share link with "Anyone with the link")
- Option B: Configure Google OAuth login:
  ```env
  GOOGLE_CLIENT_ID=your_client_id
  GOOGLE_CLIENT_SECRET=your_client_secret
  ```
  Then log in through the app before scanning

#### 3. **Folder Contains No Supported Images**

FaceFetch supports these image formats:
- ✅ JPG, JPEG, PNG, WebP, BMP
- ✅ TIFF, HEIC, HEIF, JFIF, GIF

**Testing your folder:**

Run the diagnostic script to check what files are in your folder:
```bash
python test_drive_connection.py "https://drive.google.com/drive/folders/YOUR_FOLDER_ID"
```

This will show:
- Whether your API key works
- How many files are in the folder
- Which files are supported vs unsupported
- Detailed error messages if something is wrong

#### 4. **Files are in Subfolders**

FaceFetch only scans the root level of the folder. Make sure images are not nested in subfolders.

#### 5. **Folder Link is Invalid**

Make sure your folder link looks like:
```
https://drive.google.com/drive/folders/1ABCdefGHI...
```

### Other Common Issues

#### Server crashes during scan (OOM/Memory errors)
- Reduce batch size in the UI (if available)
- Use HOG model instead of CNN for detection
- Consider upgrading your hosting plan if on free tier

#### Face not being detected in uploaded selfies
- Use clear, well-lit photos
- Face should be front-facing (no profile shots)
- Avoid sunglasses, masks, or heavy face coverage
- Upload 3-5 different selfies for better accuracy

#### MongoDB connection errors
- Verify your `MONGO_URI` in `.env`
- Check if MongoDB Atlas IP whitelist includes your server's IP (or use 0.0.0.0/0 for testing)
- For local development, ensure MongoDB is running: `mongod`

</details>

---

## 📞 Support

If you encounter issues not covered here, please:
1. Run the diagnostic script: `python test_drive_connection.py <your_folder_url>`
2. Check the server logs for detailed error messages
3. Open an issue on GitHub with the diagnostic output

