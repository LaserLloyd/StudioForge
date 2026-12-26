# forms

A field for a secret, and a form in steps. Files: `ui-forms.js`, `ui-forms.css`. Needs: core.

```html
<input class="ui-input" type="password" name="api_key" data-ui-secret data-copy>

<form id="setup">
  <fieldset data-step="Account"><label class="ui-field">...<input class="ui-input" name="user" required></label></fieldset>
  <fieldset data-step="Models" data-key="models">...</fieldset>
</form>
```

```js
UIComponents.steps(document.querySelector('#setup'), {
  check: (step, form) => step !== 'models' || form.model.value !== '',
  onFinish: (data) => fetch('/api/setup', { method: 'POST', body: data })
});
```

`secret(input, { copy, hideAfter })`: a button to look at it, one to copy it (`data-copy`). It hides again after 20 seconds, when the page is left and before the form is sent. Returns `{ show(on), hide(), destroy() }`.

| `steps` option | Meaning |
|---|---|
| `check(step, form)` | before going on; false or a promise of false stays. `step` is `data-key`, else the name |
| `skip(step)` | true leaves the step out |
| `onStep(n)` `onFinish(formData, form)` | after a change of step; at the end. An error is shown and the form stays |
| `finish` | words of the last button |

Returns `{ go(n), next(), back(), step, total, update(), destroy() }`. The buttons are made for you.

**Built in, do not write again:** the browser's own checks (`required`, `pattern`) step by step, Enter for the next step, focus on the first field, where the person is, spoken.

**Do not** send a stored secret back to the page: send only whether there is one.
