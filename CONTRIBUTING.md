# Contributing

Thanks for wanting to help! This repo is meant for students, so every fix or improvement helps the next person who takes the course.

## Ways to help

- **Fix a mistake** in a notebook, script, or Flask app.
- **Improve an explanation** or add clearer comments, in English or Arabic.
- **Optimize feature extraction or model hyperparameters** and share your benchmark results.
- **Ask a question** by opening an issue if something isn't clear.

## How to contribute

1. Fork the repo and create a branch: `git checkout -b fix/arasl-readme-typo`
2. Make your change. Keep notebooks runnable from top to bottom and use relative paths.
3. Install the requirements and verify your change works:
   ```bash
   pip install -r project-arasl/requirements.txt
   python project-arasl/app_svm.py
   ```
4. Open a pull request describing what you changed and why.

## Guidelines

- Do **not** commit large pre-trained model files (`*.pkl`, `*.joblib`), full datasets (`ArASL_Database/`, `archive/`), or archives (`*.zip`, `*.rar`).
- Clear notebook outputs that contain local machine paths or personal information before committing.
- Be kind. We're all students here. See the [Code of Conduct](CODE_OF_CONDUCT.md).

<div dir="rtl">

## بالعربي

أي تصحيح أو تحسين في الكود أو شرح أوضح مرحب بيه جدًا. اعمل Fork، عدّل، وافتح Pull Request وقول عدلت إيه وليه. ولو عندك سؤال افتح Issue.

</div>
