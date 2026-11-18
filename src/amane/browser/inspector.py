"""Amane Form Inspector - Strictly read-only browser form discovery and constraint analysis."""

from __future__ import annotations

import re
from typing import Any

from playwright.async_api import Page

from amane.browser.models import InspectedField, InspectedForm, InspectedOption


class FormInspector:
    """Discovers forms and form fields in a browser page in a strictly read-only manner."""

    def __init__(self, page: Page) -> None:
        self.page = page

    async def inspect_forms(self) -> list[InspectedForm]:
        """Inspects all forms and loose controls on the page.

        Guarantees:
        - Strictly read-only: does not click, focus, type, submit, or mutate the DOM.
        - Robust against shadow DOM and accessible labels (aria-label, aria-labelledby, label[for]).
        - Identifies submit controls to explicitly exclude them from mapping and filling.
        """
        raw_forms: list[dict[str, Any]] = await self.page.evaluate(
            """
            () => {
                const results = [];

                function getLabelForElement(el) {
                    // 1. Explicit aria-label
                    if (el.getAttribute('aria-label')) {
                        return el.getAttribute('aria-label').trim();
                    }

                    // 2. aria-labelledby
                    if (el.getAttribute('aria-labelledby')) {
                        const ids = el.getAttribute('aria-labelledby').split(/\\s+/);
                        const texts = ids.map(id => {
                            const target = document.getElementById(id);
                            return target ? target.innerText.trim() : '';
                        }).filter(Boolean);
                        if (texts.length > 0) return texts.join(' ');
                    }

                    // 3. Associated <label for="id">
                    if (el.id) {
                        const lbl = document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
                        if (lbl && lbl.innerText.trim()) return lbl.innerText.trim();
                    }

                    // 4. Wrapping <label>
                    const parentLabel = el.closest('label');
                    if (parentLabel && parentLabel.innerText.trim()) {
                        // Clone and remove inputs to get just the text
                        const clone = parentLabel.cloneNode(true);
                        const inputs = clone.querySelectorAll('input, select, textarea');
                        inputs.forEach(i => i.remove());
                        if (clone.innerText.trim()) return clone.innerText.trim();
                    }

                    // 5. Placeholder
                    if (el.getAttribute('placeholder')) {
                        return el.getAttribute('placeholder').trim();
                    }

                    // 6. Name or ID fallback
                    return el.name || el.id || '';
                }

                function getFieldGroup(el) {
                    const fieldset = el.closest('fieldset');
                    if (fieldset) {
                        const legend = fieldset.querySelector('legend');
                        if (legend && legend.innerText.trim()) {
                            return legend.innerText.trim();
                        }
                    }
                    return null;
                }

                function inspectControls(container, formId) {
                    const fields = [];
                    const submitControls = [];

                    const elements = container.querySelectorAll('input, select, textarea, button');
                    elements.forEach((el, index) => {
                        const tag = el.tagName.toLowerCase();
                        const type = (el.getAttribute('type') || (tag === 'textarea' ? 'textarea' : tag === 'select' ? 'select' : 'text')).toLowerCase();

                        // Detect submit controls
                        if (tag === 'button' && (type === 'submit' || !type || type === '')) {
                            submitControls.push({
                                element_tag: 'button',
                                type: type,
                                text: el.innerText.trim(),
                                id: el.id || '',
                                name: el.name || '',
                                selector: el.id ? `#${CSS.escape(el.id)}` : `button:has-text("${el.innerText.trim()}")`
                            });
                            return;
                        }
                        if (tag === 'input' && (type === 'submit' || type === 'image')) {
                            submitControls.push({
                                element_tag: 'input',
                                type: type,
                                text: el.value || '',
                                id: el.id || '',
                                name: el.name || '',
                                selector: el.id ? `#${CSS.escape(el.id)}` : `input[type="${type}"]`
                            });
                            return;
                        }

                        if (type === 'button' || type === 'reset') return;

                        const options = [];
                        if (tag === 'select') {
                            el.querySelectorAll('option').forEach(opt => {
                                options.push({
                                    value: opt.value || opt.text,
                                    text: opt.text.trim(),
                                    selected: opt.selected
                                });
                            });
                        }

                        const fid = el.id || el.name || `field_${index}`;
                        const selector = el.id ? `#${CSS.escape(el.id)}` : el.name ? `[name="${CSS.escape(el.name)}"]` : `${tag}:nth-of-type(${index + 1})`;

                        fields.push({
                            field_id: fid,
                            name: el.name || null,
                            element_tag: tag,
                            input_type: type,
                            label: getLabelForElement(el),
                            accessible_name: el.getAttribute('aria-label') || null,
                            placeholder: el.getAttribute('placeholder') || null,
                            is_required: el.hasAttribute('required') || el.getAttribute('aria-required') === 'true',
                            is_disabled: el.disabled || el.hasAttribute('disabled'),
                            is_readonly: el.readOnly || el.hasAttribute('readonly'),
                            max_length: el.maxLength > 0 ? el.maxLength : null,
                            min_length: el.minLength > 0 ? el.minLength : null,
                            pattern: el.getAttribute('pattern') || null,
                            min_value: el.getAttribute('min') || null,
                            max_value: el.getAttribute('max') || null,
                            accept: el.getAttribute('accept') || null,
                            options: options,
                            field_group: getFieldGroup(el),
                            form_id: formId,
                            dom_selector: selector
                        });
                    });

                    return { fields, submitControls };
                }

                const forms = document.querySelectorAll('form');
                if (forms.length > 0) {
                    forms.forEach((form, fIdx) => {
                        const formId = form.id || form.name || `form_${fIdx}`;
                        const { fields, submitControls } = inspectControls(form, formId);
                        results.push({
                            form_id: formId,
                            name: form.name || null,
                            action_url: form.getAttribute('action') || window.location.href,
                            http_method: (form.getAttribute('method') || 'GET').toUpperCase(),
                            fields: fields,
                            submit_controls: submitControls
                        });
                    });
                } else {
                    const { fields, submitControls } = inspectControls(document.body, 'document');
                    if (fields.length > 0 || submitControls.length > 0) {
                        results.push({
                            form_id: 'document_body',
                            name: null,
                            action_url: window.location.href,
                            http_method: 'POST',
                            fields: fields,
                            submit_controls: submitControls
                        });
                    }
                }

                return results;
            }
            """
        )

        inspected_forms: list[InspectedForm] = []
        for rf in raw_forms:
            fields = [
                InspectedField(
                    field_id=f["field_id"],
                    name=f["name"],
                    element_tag=f["element_tag"],
                    input_type=f["input_type"],
                    label=f["label"],
                    accessible_name=f["accessible_name"],
                    placeholder=f["placeholder"],
                    is_required=f["is_required"],
                    is_disabled=f["is_disabled"],
                    is_readonly=f["is_readonly"],
                    max_length=f["max_length"],
                    min_length=f["min_length"],
                    pattern=f["pattern"],
                    min_value=f.get("min_value"),
                    max_value=f.get("max_value"),
                    accept=f["accept"],
                    options=[InspectedOption(**opt) for opt in f["options"]],
                    field_group=f["field_group"],
                    form_id=f["form_id"],
                    dom_selector=f["dom_selector"],
                )
                for f in rf["fields"]
            ]

            inspected_forms.append(
                InspectedForm(
                    form_id=rf["form_id"],
                    name=rf["name"],
                    action_url=rf["action_url"],
                    http_method=rf["http_method"],
                    fields=fields,
                    submit_controls=rf["submit_controls"],
                )
            )

        return inspected_forms
