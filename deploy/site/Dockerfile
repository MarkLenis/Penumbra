# The public site (npm run build:penumbra) in nginx, for Azure Container Apps: the subscription's policy allows no
# Static Web App, so this container serves the pages with the headers of public/staticwebapp.config.json.
# Build context: the folder deploy/azure/deploy.ps1 stages: html/ (dist-penumbra) and headers.inc (made from the
# built staticwebapp.config.json). No secrets: the site has none.
FROM nginxinc/nginx-unprivileged:alpine
COPY deploy/site/nginx.conf /etc/nginx/conf.d/default.conf
COPY headers.inc /etc/nginx/headers.inc
COPY html/ /usr/share/nginx/html/
EXPOSE 8080
