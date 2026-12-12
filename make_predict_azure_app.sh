
#!/bin/bash

APP_URL="https://wine-quality-flask-azure-2514505.azurewebsites.net"

curl -X POST "$APP_URL/predict" \
-H "Content-Type: application/json" \
-d '{"features":[7.4,0.7,0.0,1.9,0.076,11.0,34.0,0.9978,3.51,0.56,9.4]}'
