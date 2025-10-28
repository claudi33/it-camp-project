from flask import Flask, render_template, request, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from flask_admin import Admin
from flask_admin.contrib.sqla import ModelView

app = Flask(__name__, static_folder='static', template_folder='templates')
app.secret_key = 'supersecretkey123'
app.config["SQLALCHEMY_DATABASE_URI"] = 'sqlite:///users.db'
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password = db.Column(db.String(20), nullable=False)

@app.route('/')
def home():
    return redirect(url_for('signin'))

@app.route('/main')
def main():
    return render_template('index.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')

        if User.query.filter_by(username=username).first(): #? filter_by is like SELECT * FROM users WHERE username ==...; first() takes the first thing what is appropriate
            flash('User already exists')
            return render_template('signup.html')

        new_user = User(username=username, password=password)
        db.session.add(new_user)
        db.session.commit()
        flash('Account created! You can now sign in')
        return redirect(url_for('signin'))
    
    return render_template('signup.html')


@app.route('/signin', methods=['GET', 'POST'])
def signin():
    if request.method == "POST":
        username = request.form.get('username')
        password = request.form.get('password')

        user = User.query.filter_by(username=username).first()
        if not user:
            flash('User not found. Please sign up first')
            return redirect(url_for('signup'))
        
        if user.password == password:
            return redirect(url_for('main'))
        else:
            flash('Wrong password')

    return render_template('signin.html')


@app.route('/animals')
def animals():
    return render_template('animals.html')

@app.route('/info')
def info():
    return render_template('info.html')

@app.route('/stickman')
def stickman():
    return render_template('stickman.html')

admin = Admin(app, name='My Admin')
admin.add_view(ModelView(User, db.session))

if __name__ == '__main__':
    with app.app_context():
        db.create_all()

    app.run(host='127.0.0.1', port=5000, debug=True)