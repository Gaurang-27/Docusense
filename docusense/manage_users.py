"""Trusted local user provisioning: python -m docusense.manage_users create ..."""
import argparse
from getpass import getpass
import sqlite3

from .repository import Repository
from .security import hash_password


def main():
    parser = argparse.ArgumentParser(description='Provision local DocuSense accounts.')
    sub = parser.add_subparsers(dest='action', required=True)
    create = sub.add_parser('create')
    create.add_argument('--email', required=True)
    create.add_argument('--role', choices=('admin', 'user'), required=True)
    args = parser.parse_args()
    from .config import Settings
    settings = Settings.load()
    repo = Repository(settings.state_dir / 'application.sqlite3')
    password = getpass('Password (12+ characters): ')
    confirm = getpass('Confirm password: ')
    if password != confirm:
        parser.error('Passwords do not match.')
    try:
        repo.create_user(args.email, hash_password(password), args.role)
    except (ValueError, sqlite3.IntegrityError) as exc:
        parser.error('Invalid password or account already exists.')
    print(f'Created {args.role} account for {args.email.lower().strip()}.')


if __name__ == '__main__':
    main()
