#!/bin/sh
# Nginx entrypoint script that selects config based on ENVIRONMENT variable
# ENVIRONMENT is passed from Docker Compose via env_file (agents/.env)

set -e

# Get ENVIRONMENT from Docker Compose environment variable
# Default to production if not set
ENVIRONMENT=${ENVIRONMENT:-production}

# Debug: Show what environment we detected
echo "🔍 Detected ENVIRONMENT: '${ENVIRONMENT}'"

# Normalize to lowercase for comparison
ENV_LOWER=$(echo "$ENVIRONMENT" | tr '[:upper:]' '[:lower:]')

# Select the appropriate nginx config file
if [ "$ENV_LOWER" = "dev" ]; then
    echo "🔧 Using DEV nginx configuration (1 container)"
    if [ -f /etc/nginx/nginx.dev.conf ]; then
        cp /etc/nginx/nginx.dev.conf /etc/nginx/nginx.conf
    else
        echo "⚠️  Warning: nginx.dev.conf not found, using default"
    fi
else
    echo "🔧 Using PRODUCTION nginx configuration (20 containers)"
    if [ -f /etc/nginx/nginx.prod.conf ]; then
        cp /etc/nginx/nginx.prod.conf /etc/nginx/nginx.conf
    else
        echo "⚠️  Warning: nginx.prod.conf not found, using default"
    fi
fi

# Debug: Show which config file was selected
echo "📄 Using nginx config: /etc/nginx/nginx.conf"

# Test nginx configuration
nginx -t

# Execute the original nginx entrypoint with all arguments
exec /docker-entrypoint.sh "$@"

