from fastapi import FastAPI, File, HTTPException, UploadFile


# Importing Router
from .routers.imageAnalysisRouter import router

app = FastAPI()


# Adding ImageAnalysisRouter
app.include_router(router)

