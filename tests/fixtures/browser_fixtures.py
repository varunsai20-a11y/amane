"""Local HTML Fixtures for Gate 3 Form Inspection, Gate 4 Review, and Gate 5 Form Filling Tests."""

FIXTURE_COMPREHENSIVE_APPLICATION_FORM = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Acme Corp Software Engineer Application</title>
</head>
<body>
    <h1>Application for Software Engineer</h1>
    <form id="job-application-form" action="https://external-careers.example.com/api/v1/apply" method="POST">
        <!-- 1. Personal Information Section -->
        <fieldset>
            <legend>Personal Information</legend>
            <p>
                <label for="full_name">Full Legal Name *</label>
                <input type="text" id="full_name" name="candidate_name" required maxlength="100" placeholder="e.g. Jane Doe">
            </p>
            <p>
                <label for="email_addr">Email Address *</label>
                <input type="email" id="email_addr" name="email" required placeholder="jane@example.com">
            </p>
            <p>
                <label for="phone_num">Phone Number</label>
                <input type="tel" id="phone_num" name="phone" pattern="[0-9+\\- ]+" placeholder="+1-555-0199">
            </p>
            <p>
                <label for="linkedin">LinkedIn Profile URL</label>
                <input type="url" id="linkedin" name="linkedin_url" placeholder="https://linkedin.com/in/username">
            </p>
            <p>
                <label for="github">GitHub Profile URL</label>
                <input type="url" id="github" name="github_url" placeholder="https://github.com/username">
            </p>
        </fieldset>

        <!-- 2. Attachments Section -->
        <fieldset>
            <legend>Application Documents</legend>
            <p>
                <label for="resume_file">Upload Resume / CV (PDF or DOCX) *</label>
                <input type="file" id="resume_file" name="resume" required accept=".pdf,.docx">
            </p>
            <p>
                <label for="cover_letter_text">Cover Letter</label>
                <textarea id="cover_letter_text" name="cover_letter" rows="5" maxlength="3000" placeholder="Introduce yourself..."></textarea>
            </p>
        </fieldset>

        <!-- 3. Education Section -->
        <fieldset>
            <legend>Education Details</legend>
            <p>
                <label for="university_name">University / College</label>
                <input type="text" id="university_name" name="institution" placeholder="University of Example">
            </p>
            <p>
                <label for="degree_select">Degree Level</label>
                <select id="degree_select" name="degree">
                    <option value="">-- Select Degree --</option>
                    <option value="btech">Bachelor of Technology</option>
                    <option value="bs">Bachelor of Science</option>
                    <option value="ms">Master of Science</option>
                    <option value="phd">PhD</option>
                </select>
            </p>
            <p>
                <label for="grad_year">Graduation Year</label>
                <input type="number" id="grad_year" name="graduation_year" min="1970" max="2035">
            </p>
        </fieldset>

        <!-- 4. Screening Questions -->
        <fieldset>
            <legend>Screening Questions</legend>
            <p>
                <label for="q_notice">What is your official notice period in days?</label>
                <input type="text" id="q_notice" name="question_notice_period" placeholder="e.g. 30 days">
            </p>
            <p>
                <label for="q_visa">Do you require visa sponsorship to work?</label>
                <select id="q_visa" name="question_visa_sponsorship">
                    <option value="no">No</option>
                    <option value="yes">Yes</option>
                </select>
            </p>
        </fieldset>

        <!-- 5. Sensitive & Ambiguous Edge Cases -->
        <fieldset>
            <legend>Security & System Controls</legend>
            <p>
                <label for="user_password">Create Account Password</label>
                <input type="password" id="user_password" name="password" required>
            </p>
            <p>
                <label for="account_pin">Security PIN</label>
                <input type="password" id="account_pin" name="pin">
            </p>
            <p>
                <label for="readonly_ref">Reference Code (System Assigned)</label>
                <input type="text" id="readonly_ref" name="ref_code" value="REF-9876" readonly disabled>
            </p>
        </fieldset>

        <p>
            <button type="submit" id="submit-application-btn">Submit Application</button>
        </p>
    </form>
</body>
</html>
"""

FIXTURE_GATE5_STANDARD_APPLICATION = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Standard Application Form</title>
</head>
<body>
    <form id="standard-app-form" action="/apply" method="POST">
        <label for="std_name">Full Name *</label>
        <input type="text" id="std_name" name="candidate_name" required>

        <label for="std_email">Email</label>
        <input type="email" id="std_email" name="candidate_email">

        <label for="std_phone">Phone</label>
        <input type="tel" id="std_phone" name="candidate_phone">

        <label for="std_notes">Notes</label>
        <textarea id="std_notes" name="notes"></textarea>

        <label for="std_password">Password</label>
        <input type="password" id="std_password" name="password">

        <button type="submit" id="std-submit-btn">Apply Now</button>
    </form>
</body>
</html>
"""

FIXTURE_AMBIGUOUS_REPEATED_FIELDS = """
<!DOCTYPE html>
<html>
<head><title>Ambiguous Fields Form</title></head>
<body>
    <form id="multi-contact-form" action="/contact" method="POST">
        <!-- Competing full name fields -->
        <label for="name_1">Candidate Full Name</label>
        <input type="text" id="name_1" name="primary_name">

        <label for="name_2">Alternate Full Name</label>
        <input type="text" id="name_2" name="secondary_name">

        <!-- Competing phone numbers -->
        <label for="phone_mobile">Mobile Phone</label>
        <input type="tel" id="phone_mobile" name="mobile_phone">

        <label for="phone_home">Home Phone</label>
        <input type="tel" id="phone_home" name="home_phone">

        <button type="submit" id="btn-save">Save Details</button>
    </form>
</body>
</html>
"""

FIXTURE_UNUSUAL_METHODS_AND_LOOSE_CONTROLS = """
<!DOCTYPE html>
<html>
<head><title>Loose Controls Form</title></head>
<body>
    <!-- Loose controls without enclosing <form> -->
    <div id="survey-container">
        <label for="loose_email" aria-label="Candidate Contact Email">Your Email</label>
        <input type="email" id="loose_email" placeholder="email@example.com">

        <label for="loose_github">GitHub Repository Link</label>
        <input type="text" id="loose_github">

        <button type="button" id="loose_submit">Save Profile</button>
    </div>
</body>
</html>
"""

FIXTURE_GATE5_RADIO_CHECKBOX = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Radio and Checkbox Controls Application</title>
</head>
<body>
    <form id="preferences-form" action="/apply-preferences" method="POST">
        <fieldset>
            <legend>Work Preferences</legend>
            <p>
                <label><input type="radio" id="auth_citizen" name="work_auth" value="citizen"> US Citizen</label>
                <label><input type="radio" id="auth_visa" name="work_auth" value="visa"> Work Visa</label>
            </p>
            <p>
                <label><input type="checkbox" id="relocate_opt" name="willing_to_relocate" value="yes"> Willing to Relocate</label>
            </p>
            <p>
                <label><input type="checkbox" id="terms_agree" name="agree_to_terms" value="true" required> I agree to privacy policy</label>
            </p>
        </fieldset>
        <button type="submit" id="pref-submit-btn">Save Preferences</button>
    </form>
</body>
</html>
"""

FIXTURE_GATE5_IMMEDIATE_UPLOAD = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Immediate Upload Simulation Form</title>
    <script>
        function handleFileSelection(event) {
            const statusEl = document.getElementById('upload-status');
            if (event.target.files && event.target.files.length > 0) {
                statusEl.innerText = 'Immediate Upload Triggered: ' + event.target.files[0].name;
                // Dispatch custom event to simulate async transmission
                window.__uploadTriggered = true;
            }
        }
    </script>
</head>
<body>
    <form id="upload-form" action="/submit-docs" method="POST">
        <label for="immediate_cv_file">Upload CV (Transmits Immediately on Selection)</label>
        <input type="file" id="immediate_cv_file" name="immediate_cv" onchange="handleFileSelection(event)">
        <span id="upload-status">No file selected</span>
        <button type="submit" id="doc-submit-btn">Complete Submission</button>
    </form>
</body>
</html>
"""

FIXTURE_GATE5_DYNAMIC_MUTATING_DOM = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Dynamic Mutating DOM Form</title>
</head>
<body>
    <form id="dynamic-form" action="/submit-dynamic" method="POST">
        <label for="dyn_first_name">First Name</label>
        <input type="text" id="dyn_first_name" name="first_name">
        <div id="dynamic-container"></div>
        <button type="submit" id="dyn-submit-btn">Submit</button>
    </form>
    <script>
        function injectNewField() {
            const container = document.getElementById('dynamic-container');
            const newField = document.createElement('input');
            newField.id = 'unexpected_injected_field';
            newField.name = 'injected_field';
            newField.type = 'text';
            container.appendChild(newField);
        }
    </script>
</body>
</html>
"""
