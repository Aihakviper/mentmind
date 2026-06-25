"""
MentMinds API - Main Application
"""
import os
from flask import Flask, jsonify
from flask_jwt_extended import JWTManager
from flask_cors import CORS
from flask_migrate import Migrate
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Import models and utilities
from models.user import db, bcrypt
from utils.email import mail
from config.config import config

# Import blueprints
from api.auth.routes import auth_bp


def create_app(config_name=None):
    """Application factory pattern"""
    
    if config_name is None:
        config_name = os.getenv('FLASK_ENV', 'development')
    
    app = Flask(__name__)
    
    # Load configuration
    app.config.from_object(config[config_name])
    
    # Initialize extensions
    db.init_app(app)
    bcrypt.init_app(app)
    mail.init_app(app)
    migrate = Migrate(app, db)
    jwt = JWTManager(app)
    
    # Configure CORS
    CORS(app, resources={
        r"/api/*": {
            "origins": ["http://localhost:3000", "http://localhost:8000", app.config['FRONTEND_URL']],
            "methods": ["GET", "POST", "PUT", "DELETE", "OPTIONS"],
            "allow_headers": ["Content-Type", "Authorization"],
            "supports_credentials": True
        }
    })
    
    # Register blueprints
    app.register_blueprint(auth_bp)
    
    # JWT error handlers
    @jwt.expired_token_loader
    def expired_token_callback(jwt_header, jwt_payload):
        return jsonify({
            'error': 'Token has expired',
            'message': 'Please login again'
        }), 401
    
    @jwt.invalid_token_loader
    def invalid_token_callback(error):
        return jsonify({
            'error': 'Invalid token',
            'message': 'Please provide a valid token'
        }), 401
    
    @jwt.unauthorized_loader
    def unauthorized_callback(error):
        return jsonify({
            'error': 'No authorization token provided',
            'message': 'Please login to access this resource'
        }), 401
    
    # Health check endpoint
    @app.route('/api/health', methods=['GET'])
    def health_check():
        """API health check"""
        return jsonify({
            'status': 'healthy',
            'message': 'MentMinds API is running',
            'version': '2.0.0'
        }), 200
    
    # Root endpoint
    @app.route('/', methods=['GET'])
    def index():
        """Root endpoint"""
        return jsonify({
            'message': 'Welcome to MentMinds API',
            'version': '2.0.0',
            'docs': '/api/docs'
        }), 200
    
    # 404 handler
    @app.errorhandler(404)
    def not_found(error):
        return jsonify({'error': 'Resource not found'}), 404
    
    # 500 handler
    @app.errorhandler(500)
    def internal_error(error):
        db.session.rollback()
        return jsonify({'error': 'Internal server error'}), 500
    
    # Create database tables
    with app.app_context():
        db.create_all()
    
    return app


if __name__ == '__main__':
    app = create_app()
    
    print("=" * 60)
    print("MENTMINDS API v2.0 - STARTING")
    print("=" * 60)
    print(f"Environment: {os.getenv('FLASK_ENV', 'development')}")
    print(f"Database: {app.config['SQLALCHEMY_DATABASE_URI'].split('@')[1] if '@' in app.config['SQLALCHEMY_DATABASE_URI'] else 'Not configured'}")
    print(f"Frontend URL: {app.config['FRONTEND_URL']}")
    print("\nEndpoints:")
    print("  POST   /api/auth/register          - Register new user")
    print("  POST   /api/auth/login             - Login")
    print("  POST   /api/auth/verify-email      - Verify email")
    print("  POST   /api/auth/resend-verification - Resend verification")
    print("  POST   /api/auth/forgot-password   - Request password reset")
    print("  POST   /api/auth/reset-password    - Reset password")
    print("  POST   /api/auth/refresh           - Refresh token")
    print("  GET    /api/auth/me                - Get current user")
    print("  POST   /api/auth/logout            - Logout")
    print("  GET    /api/health                 - Health check")
    print("\n" + "=" * 60)
    print("Server running on http://localhost:5000")
    print("=" * 60)
    
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True
    )
