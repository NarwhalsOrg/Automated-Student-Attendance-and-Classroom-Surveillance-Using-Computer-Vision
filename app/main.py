from fastapi import FastAPI, File, HTTPException, UploadFile


# Importing Router
from app.routers.imageAnalysisRouter import router
from app.routers.liveFaceTrackingRouter import router

app = FastAPI()


# Adding ImageAnalysisRouter
app.include_router(router)

# Adding the live object traning 
app.include_router(router)

