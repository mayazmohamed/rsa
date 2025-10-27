import os
import uvicorn
from server.main import app

if __name__ == "__main__":
    uvicorn.run(
        app,                 # <- pass the object, not the string
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8080")),
        reload=False,
    )
